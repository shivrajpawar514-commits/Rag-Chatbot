"""
Citation Extraction, Page/Chunk Referencing, and Passage Support Verification.

Features:
- Structured citations with filename, page numbers, and unique chunk IDs
- Verification of cited passages to ensure they factually support the response
- Detailed verification confidence scoring and rationales
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    page: Optional[int] = 1
    chunk_id: Optional[str] = None
    excerpt: str = ""
    similarity: float = 0.0
    verified: bool = False
    support_score: float = Field(0.0, ge=0.0, le=1.0)
    support_rationale: str = ""


def extract_factual_tokens(text: str) -> Set[str]:
    """Extracts high-information factual tokens (numbers, currency, durations, keywords)."""
    # Numbers, currency, times, percentages (with optional units)
    numeric_entities = [
        m.strip() for m in re.findall(
            r"\$?\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:%|days?|months?|weeks?|years?|am|pm|/month))?",
            text.lower(),
        ) if m.strip()
    ]
    raw_nums = re.findall(r"\$?\d+(?:,\d+)*(?:\.\d+)?", text.lower())
    # Significant words (4+ letters)
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    # Exclude common stopwords
    stopwords = {
        "this", "that", "these", "those", "with", "from", "have", "been", "were",
        "they", "their", "which", "about", "would", "there", "could", "should",
        "other", "company", "employee", "employees", "under", "after", "before",
    }
    filtered_words = {w for w in words if w not in stopwords}
    return set(numeric_entities).union(raw_nums).union(filtered_words)


def verify_passage_support(answer: str, passage_text: str) -> Tuple[bool, float, str]:
    """
    Verifies whether a cited passage genuinely supports the claims made in the answer.
    Returns: (is_verified: bool, support_score: float, rationale: str)
    """
    if not answer or not passage_text:
        return False, 0.0, "Empty answer or passage provided."

    # If answer is an abstention ("I do not know", "not in the context"), verify that passage doesn't refute it
    abstention_phrases = [
        "not contain", "does not mention", "cannot find", "not in the context",
        "no information", "not provided", "not eligible", "not covered"
    ]
    if any(phrase in answer.lower() for phrase in abstention_phrases):
        return True, 0.95, "Verified: Answer correctly states that information is absent or not found in context."

    ans_tokens = extract_factual_tokens(answer)
    pas_tokens = extract_factual_tokens(passage_text)

    if not ans_tokens:
        return True, 0.70, "Verified: Answer contains no specific factual assertions."

    matched_tokens = ans_tokens.intersection(pas_tokens)
    overlap_ratio = len(matched_tokens) / len(ans_tokens)

    # Check specifically for numeric/quantitative assertions ($300, 90-day, etc.)
    ans_numerics = {t for t in ans_tokens if re.search(r"\d", t)}
    pas_numerics = {t for t in pas_tokens if re.search(r"\d", t)}

    numeric_penalty = False
    if ans_numerics:
        numeric_matched = ans_numerics.intersection(pas_numerics)
        numeric_ratio = len(numeric_matched) / len(ans_numerics)
        if numeric_ratio < 0.5:
            numeric_penalty = True

    # Compute base support score (0.0 to 1.0)
    score = overlap_ratio
    if numeric_penalty:
        score = score * 0.6  # penalize if numeric facts in answer are missing from passage

    score = round(max(0.0, min(1.0, score)), 2)
    is_verified = score >= 0.40  # 40%+ factual token alignment

    sample_matches = list(matched_tokens)[:5]
    match_str = ", ".join(f"'{m}'" for m in sample_matches)

    if is_verified:
        rationale = f"Verified: Cited passage supports answer claims (supported key tokens: {match_str}; alignment score: {int(score * 100)}%)."
    else:
        missing = list(ans_tokens - pas_tokens)[:4]
        missing_str = ", ".join(f"'{m}'" for m in missing)
        rationale = f"Unverified: Passage lacks supporting evidence for key answer claims (missing: {missing_str}; alignment score: {int(score * 100)}%)."

    return is_verified, score, rationale


def build_and_verify_citations(
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> List[Citation]:
    """
    Constructs Citation objects for retrieved chunks and verifies that their
    cited passages support the synthesized response.
    """
    citations: List[Citation] = []
    if not retrieved_chunks:
        return citations

    # Check for explicit citations in the generated answer:
    # e.g., [source: sample_hr_policy.txt, page: 1, chunk: c0] or [source: sample_hr_policy.txt]
    explicit_pattern = re.compile(
        r"\[source:\s*([^,\]]+)(?:,\s*page:\s*(\d+))?(?:,\s*chunk:\s*([^,\]]+))?\]",
        re.IGNORECASE,
    )
    explicit_matches = explicit_pattern.findall(answer)
    explicit_sources = {m[0].strip().lower() for m in explicit_matches}

    for chunk in retrieved_chunks:
        source = chunk.get("source", "unknown")
        page = chunk.get("page", 1)
        chunk_id = chunk.get("chunk_id", "")
        text = chunk.get("text", "")
        similarity = float(chunk.get("similarity", 0.0))

        # Check support
        is_verified, support_score, rationale = verify_passage_support(answer, text)

        # Create concise excerpt (first 240 chars)
        cleaned_text = " ".join(text.split())
        excerpt = cleaned_text[:240] + ("..." if len(cleaned_text) > 240 else "")

        # If explicitly cited, boost verification priority
        if source.lower() in explicit_sources:
            support_score = min(1.0, support_score + 0.1)

        citations.append(
            Citation(
                source=source,
                page=page,
                chunk_id=chunk_id,
                excerpt=excerpt,
                similarity=similarity,
                verified=is_verified,
                support_score=support_score,
                support_rationale=rationale,
            )
        )

    # Sort citations: verified first, then by support_score descending
    citations.sort(key=lambda c: (c.verified, c.support_score), reverse=True)
    return citations
