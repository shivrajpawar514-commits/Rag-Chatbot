"""
Citation Extraction, Provenance Validation, and Passage Support Verification.

Features:
- Structured citations with document_id, filename, 1-indexed page numbers, chunk_id, and source offsets
- Provenance validation: verifies document_id exists, chunk_id belongs to that document, page is valid,
  and cited passage is present in the retrieved context
- Passage support verification to check factual and numeric claim alignment
- Detection of ungrounded inline citations fabricated by the LLM
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    document_id: Optional[str] = None
    page: Optional[int] = 1
    chunk_id: Optional[str] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    excerpt: str = ""
    similarity: float = 0.0
    verified: bool = False
    provenance_valid: bool = True
    support_score: float = Field(0.0, ge=0.0, le=1.0)
    support_rationale: str = ""


EXPLICIT_CITATION_PATTERN = re.compile(
    r"\[source:\s*([^,\]]+)(?:,\s*page:\s*(\d+))?(?:,\s*chunk:\s*([^,\]]+))?\]",
    re.IGNORECASE,
)


def extract_factual_tokens(text: str) -> Set[str]:
    """Extract high-information factual tokens (numbers, currency, durations, keywords)."""
    numeric_entities = [
        m.strip()
        for m in re.findall(
            r"\$?\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:%|days?|months?|weeks?|years?|am|pm|/month))?",
            text.lower(),
        )
        if m.strip()
    ]
    raw_nums = re.findall(r"\$?\d+(?:,\d+)*(?:\.\d+)?", text.lower())
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    stopwords = {
        "this", "that", "these", "those", "with", "from", "have", "been", "were",
        "they", "their", "which", "about", "would", "there", "could", "should",
        "other", "company", "employee", "employees", "under", "after", "before",
    }
    filtered_words = {w for w in words if w not in stopwords}
    return set(numeric_entities).union(raw_nums).union(filtered_words)


def verify_passage_support(answer: str, passage_text: str) -> Tuple[bool, float, str]:
    """
    Verify whether a cited passage supports the claims made in the answer.
    Returns (is_verified, support_score, rationale).
    """
    if not answer or not passage_text:
        return False, 0.0, "Empty answer or passage provided."

    abstention_phrases = [
        "not contain",
        "does not mention",
        "cannot find",
        "not in the context",
        "no information",
        "not provided",
        "not eligible",
        "not covered",
    ]
    if any(phrase in answer.lower() for phrase in abstention_phrases):
        return True, 0.95, "Verified: Answer abstains when context lacks the requested information."

    ans_tokens = extract_factual_tokens(answer)
    pas_tokens = extract_factual_tokens(passage_text)

    if not ans_tokens:
        return True, 0.70, "Verified: Answer contains no specific factual assertions."

    matched_tokens = ans_tokens.intersection(pas_tokens)
    overlap_ratio = len(matched_tokens) / len(ans_tokens)

    ans_numerics = {t for t in ans_tokens if re.search(r"\d", t)}
    pas_numerics = {t for t in pas_tokens if re.search(r"\d", t)}

    numeric_penalty = False
    if ans_numerics:
        numeric_matched = ans_numerics.intersection(pas_numerics)
        if len(numeric_matched) / len(ans_numerics) < 0.5:
            numeric_penalty = True

    score = overlap_ratio * (0.6 if numeric_penalty else 1.0)
    score = round(max(0.0, min(1.0, score)), 2)
    is_verified = score >= 0.40

    sample_matches = list(matched_tokens)[:5]
    match_str = ", ".join(f"'{m}'" for m in sample_matches)

    if is_verified:
        rationale = (
            f"Verified: Cited passage supports answer claims "
            f"(supported key tokens: {match_str}; alignment score: {int(score * 100)}%)."
        )
    else:
        missing = list(ans_tokens - pas_tokens)[:4]
        missing_str = ", ".join(f"'{m}'" for m in missing)
        rationale = (
            f"Unverified: Passage lacks supporting evidence for key answer claims "
            f"(missing: {missing_str}; alignment score: {int(score * 100)}%)."
        )

    return is_verified, score, rationale


def validate_citation_provenance(
    citation: Dict[str, Any],
    retrieved_chunks: List[Dict[str, Any]],
    known_document_ids: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """
    Validate citation provenance:
    1. document_id exists (if known_document_ids provided)
    2. chunk_id belongs to that document/source
    3. page metadata is present and >= 1
    4. cited passage is among the retrieved context
    """
    source = str(citation.get("source") or "").strip()
    doc_id = citation.get("document_id")
    chunk_id = citation.get("chunk_id")
    page = citation.get("page")

    if not source:
        return False, "Missing source filename."

    if page is None or not isinstance(page, int) or page < 1:
        return False, "Invalid or missing page metadata."

    if known_document_ids is not None:
        if not doc_id or doc_id not in known_document_ids:
            return False, "Referenced document_id does not exist in document registry."

    matching = [
        c
        for c in retrieved_chunks
        if (chunk_id and c.get("chunk_id") == chunk_id)
        or (not chunk_id and c.get("source") == source and int(c.get("page", 1) or 1) == page)
    ]
    if not matching:
        return False, "Cited passage was not in retrieved context."

    matched_chunk = matching[0]
    if matched_chunk.get("source") != source:
        return False, "chunk_id does not belong to cited source document."
    if doc_id and matched_chunk.get("document_id") and matched_chunk.get("document_id") != doc_id:
        return False, "chunk_id does not belong to cited document_id."

    return True, "Provenance verified."


def find_ungrounded_inline_citations(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> List[str]:
    """Return any inline [source: ...] citations in answer not backed by retrieved_chunks."""
    if not answer:
        return []
    retrieved_sources = {str(c.get("source", "")).strip().lower() for c in retrieved_chunks}
    retrieved_chunk_ids = {str(c.get("chunk_id", "")).strip().lower() for c in retrieved_chunks if c.get("chunk_id")}

    ungrounded = []
    for src, page_str, cid in EXPLICIT_CITATION_PATTERN.findall(answer):
        src_norm = src.strip().lower()
        cid_norm = cid.strip().lower() if cid else ""
        if src_norm not in retrieved_sources:
            ungrounded.append(f"{src.strip()} (unknown source)")
        elif cid_norm and retrieved_chunk_ids and cid_norm not in retrieved_chunk_ids:
            ungrounded.append(f"{src.strip()} chunk={cid.strip()} (unknown chunk)")
    return ungrounded


def build_and_verify_citations(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    known_document_ids: Optional[Set[str]] = None,
) -> List[Citation]:
    """
    Construct Citation objects strictly from retrieved chunks used in the answer context
    and validate both provenance and passage claim support.
    """
    citations: List[Citation] = []
    if not retrieved_chunks:
        return citations

    explicit_matches = EXPLICIT_CITATION_PATTERN.findall(answer)
    explicit_sources = {m[0].strip().lower() for m in explicit_matches}

    for chunk in retrieved_chunks:
        source = chunk.get("source", "unknown")
        document_id = chunk.get("document_id")
        page_raw = chunk.get("page", 1)
        try:
            page = int(page_raw)
        except (TypeError, ValueError):
            page = 0
        chunk_id = chunk.get("chunk_id", "")
        text = chunk.get("text", "")
        similarity = float(chunk.get("similarity", 0.0))
        char_start = chunk.get("char_start")
        char_end = chunk.get("char_end")

        provenance_ok, prov_reason = validate_citation_provenance(
            {
                "source": source,
                "document_id": document_id,
                "page": page,
                "chunk_id": chunk_id,
            },
            retrieved_chunks=retrieved_chunks,
            known_document_ids=known_document_ids,
        )

        is_verified, support_score, rationale = verify_passage_support(answer, text)
        if not provenance_ok:
            is_verified = False
            support_score = 0.0
            rationale = f"Unverified provenance: {prov_reason}"

        cleaned_text = " ".join(text.split())
        excerpt = cleaned_text[:240] + ("..." if len(cleaned_text) > 240 else "")

        if provenance_ok and source.lower() in explicit_sources:
            support_score = min(1.0, round(support_score + 0.1, 2))

        citations.append(
            Citation(
                source=source,
                document_id=document_id,
                page=page if page >= 1 else None,
                chunk_id=chunk_id,
                char_start=char_start,
                char_end=char_end,
                excerpt=excerpt,
                similarity=similarity,
                verified=is_verified,
                provenance_valid=provenance_ok,
                support_score=support_score,
                support_rationale=rationale,
            )
        )

    citations.sort(key=lambda c: (c.provenance_valid, c.verified, c.support_score), reverse=True)
    return citations
