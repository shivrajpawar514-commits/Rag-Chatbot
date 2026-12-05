"""
Evaluation Engine, Retrieval Comparison, and Hyperparameter Benchmarking for GroundDoc-RAG.

Features:
- Separate, decoupled measurement of Retrieval Quality vs. Answer Quality
- Information retrieval metrics: Hit Rate@K, MRR, Precision@K, Recall@K, Keyword Coverage
- Generation metrics: Token F1, Citation-Supported Faithfulness, Citation Verification Rate, Abstention Accuracy
- Operational telemetry: p50/p95 latency, error rate, dataset/model metadata
- Reproducible retrieval comparison across dense-only, BM25-only, hybrid-RRF, and hybrid+reranker
"""

from datetime import datetime, timezone
import json
import logging
import math
import re
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app import config
from app.citations import build_and_verify_citations, verify_passage_support

logger = logging.getLogger(__name__)


# ---------- Evaluation Metrics Models ----------

class RetrievalMetrics(BaseModel):
    hit_rate: float = Field(..., description="1.0 if any expected source retrieved in top K, else 0.0")
    reciprocal_rank: float = Field(..., description="1 / rank of the first relevant document")
    precision_at_k: float = Field(..., description="Proportion of retrieved sources that are relevant")
    recall_at_k: float = Field(..., description="Proportion of relevant sources that were retrieved")
    keyword_coverage: float = Field(..., description="Fraction of expected keywords present in retrieved context")
    retrieval_latency_ms: float = Field(..., description="Retrieval latency in milliseconds")
    retrieved_sources: List[str] = []
    expected_sources: List[str] = []


class AnswerMetrics(BaseModel):
    token_f1: float = Field(..., description="Token-level F1 score between generated and expected answer")
    token_precision: float = Field(...)
    token_recall: float = Field(...)
    faithfulness: float = Field(..., description="Passage-verified claim support score (0-100)")
    citation_verification_rate: float = Field(..., description="Proportion of citations verified against text")
    abstention_accuracy: float = Field(..., description="1.0 if abstention behavior matches expectation, else 0.0")


class EvaluationItemResult(BaseModel):
    id: str
    question: str
    category: str
    retrieval: RetrievalMetrics
    answer: Optional[AnswerMetrics] = None
    generated_answer: Optional[str] = None
    expected_answer: Optional[str] = None
    total_latency_ms: float = 0.0
    error: Optional[str] = None


class BenchmarkRunSummary(BaseModel):
    total_eval_queries: int
    dataset_version: str = "2.0"
    evaluation_date: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    mean_hit_rate: float
    mean_mrr: float
    mean_precision_at_k: float = 0.0
    mean_recall_at_k: float = 0.0
    mean_keyword_coverage: float
    mean_retrieval_latency_ms: float
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    error_rate: float = 0.0
    mean_answer_f1: Optional[float] = None
    mean_faithfulness: Optional[float] = None
    mean_citation_verification_rate: Optional[float] = None
    mean_abstention_accuracy: Optional[float] = None
    tested_params: Dict[str, Any] = {}
    timestamp: float = Field(default_factory=time.time)
    items: List[EvaluationItemResult] = []


# ---------- Metric Calculation Utilities ----------

def tokenize_for_eval(text: str) -> List[str]:
    """Extract lowercased alphanumeric tokens."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


def compute_percentile(values: List[float], pct: float) -> float:
    """Compute percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(len(ordered) - 1, low + 1)
    frac = rank - low
    val = ordered[low] + frac * (ordered[high] - ordered[low])
    return round(float(val), 2)


def compute_token_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """Compute token-level Precision, Recall, and F1 between prediction and ground truth."""
    pred_tokens = tokenize_for_eval(prediction)
    gold_tokens = tokenize_for_eval(ground_truth)

    if not pred_tokens or not gold_tokens:
        match = pred_tokens == gold_tokens
        val = 1.0 if match else 0.0
        return val, val, val

    pred_counts: Dict[str, int] = {}
    for t in pred_tokens:
        pred_counts[t] = pred_counts.get(t, 0) + 1

    gold_counts: Dict[str, int] = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1

    common_tokens = set(pred_counts.keys()).intersection(set(gold_counts.keys()))
    num_same = sum(min(pred_counts[t], gold_counts[t]) for t in common_tokens)
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * (precision * recall) / (precision + recall)
    return round(precision, 4), round(recall, 4), round(f1, 4)


def compute_retrieval_metrics(
    retrieved_sources: List[str],
    retrieved_text: str,
    expected_sources: List[str],
    expected_keywords: List[str],
    latency_ms: float = 0.0,
) -> RetrievalMetrics:
    """Calculate retrieval quality metrics independently of generation quality."""
    norm_retrieved = [s.strip().lower() for s in retrieved_sources]
    norm_expected = [s.strip().lower() for s in expected_sources]

    if not norm_expected:
        return RetrievalMetrics(
            hit_rate=1.0,
            reciprocal_rank=1.0,
            precision_at_k=1.0,
            recall_at_k=1.0,
            keyword_coverage=1.0,
            retrieval_latency_ms=latency_ms,
            retrieved_sources=retrieved_sources,
            expected_sources=expected_sources,
        )

    hit_rate = 0.0
    reciprocal_rank = 0.0
    relevant_positions = 0
    matched_expected: set = set()

    for idx, s in enumerate(norm_retrieved, 1):
        matched_this_pos = [exp for exp in norm_expected if exp in s or s in exp]
        if matched_this_pos:
            if hit_rate == 0.0:
                hit_rate = 1.0
                reciprocal_rank = 1.0 / idx
            relevant_positions += 1
            matched_expected.update(matched_this_pos)

    precision_at_k = round(relevant_positions / max(1, len(norm_retrieved)), 4)
    recall_at_k = round(len(matched_expected) / max(1, len(set(norm_expected))), 4)

    if expected_keywords:
        lower_context = retrieved_text.lower()
        matched_kw = sum(1 for kw in expected_keywords if kw.lower() in lower_context)
        keyword_coverage = round(matched_kw / len(expected_keywords), 4)
    else:
        keyword_coverage = 1.0

    return RetrievalMetrics(
        hit_rate=hit_rate,
        reciprocal_rank=round(reciprocal_rank, 4),
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        keyword_coverage=keyword_coverage,
        retrieval_latency_ms=latency_ms,
        retrieved_sources=retrieved_sources,
        expected_sources=expected_sources,
    )


# ---------- Evaluation Runner ----------

def load_evaluation_set(eval_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load the fixed evaluation dataset."""
    path = Path(eval_path or config.EVALUATION_SET_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation set not found at {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("items", [])


def evaluate_retrieval(
    retriever_func: Callable[[str, int], Tuple[List[str], str]],
    top_k: int = 4,
    eval_set: Optional[List[Dict[str, Any]]] = None,
    include_negative_controls: bool = False,
) -> BenchmarkRunSummary:
    """
    Evaluate retrieval quality independently from generation.
    By default filters out negative controls (expected_sources == []) unless requested
    so retrieval Recall@K / MRR reflect true retrievable queries.
    """
    raw_items = eval_set or load_evaluation_set()
    items = (
        raw_items
        if include_negative_controls
        else [it for it in raw_items if it.get("expected_sources")]
    )
    if not items:
        items = raw_items

    results: List[EvaluationItemResult] = []
    hit_rates, mrrs, precisions, recalls, coverages, latencies = [], [], [], [], [], []
    errors = 0

    for item in items:
        q = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])

        t0 = time.perf_counter()
        err_msg = None
        try:
            sources, context_text = retriever_func(q, top_k)
        except Exception as e:
            logger.error("Error retrieving for eval query %s: %s", item.get("id"), e)
            sources, context_text = [], ""
            err_msg = type(e).__name__
            errors += 1
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        ret_metrics = compute_retrieval_metrics(
            sources, context_text, expected_sources, expected_keywords, latency_ms
        )

        hit_rates.append(ret_metrics.hit_rate)
        mrrs.append(ret_metrics.reciprocal_rank)
        precisions.append(ret_metrics.precision_at_k)
        recalls.append(ret_metrics.recall_at_k)
        coverages.append(ret_metrics.keyword_coverage)
        latencies.append(latency_ms)

        results.append(
            EvaluationItemResult(
                id=item.get("id", ""),
                question=q,
                category=item.get("category", "general"),
                retrieval=ret_metrics,
                total_latency_ms=latency_ms,
                error=err_msg,
            )
        )

    n = max(1, len(items))
    return BenchmarkRunSummary(
        total_eval_queries=len(items),
        mean_hit_rate=round(sum(hit_rates) / n, 4),
        mean_mrr=round(sum(mrrs) / n, 4),
        mean_precision_at_k=round(sum(precisions) / n, 4),
        mean_recall_at_k=round(sum(recalls) / n, 4),
        mean_keyword_coverage=round(sum(coverages) / n, 4),
        mean_retrieval_latency_ms=round(sum(latencies) / n, 2),
        p50_latency_ms=compute_percentile(latencies, 50),
        p95_latency_ms=compute_percentile(latencies, 95),
        error_rate=round(errors / n, 4),
        tested_params={"top_k": top_k},
        items=results,
    )


def evaluate_pipeline(
    pipeline,
    eval_set: Optional[List[Dict[str, Any]]] = None,
    top_k: Optional[int] = None,
    tenant_id: str = "default",
) -> BenchmarkRunSummary:
    """
    Run end-to-end evaluation on the active RAG pipeline, measuring Retrieval Quality,
    Answer Quality (via passage support verification and abstention accuracy), and operational latencies.
    """
    items = eval_set or load_evaluation_set()
    results: List[EvaluationItemResult] = []

    hit_rates, mrrs, precisions, recalls, coverages = [], [], [], [], []
    ret_latencies, total_latencies = [], []
    f1_scores, faithfulness_scores, citation_rates, abstention_scores = [], [], [], []
    errors = 0

    k = top_k or config.RETRIEVAL_TOP_K

    for item in items:
        q = item["question"]
        expected_sources = item.get("expected_sources", [])
        expected_keywords = item.get("expected_keywords", [])
        gold_answer = item.get("expected_answer", "")
        expected_abstain = bool(item.get("expected_abstain", False))

        t0 = time.perf_counter()
        err_msg = None
        try:
            res = pipeline.ask(q, tenant_id=tenant_id)
            answer = res.get("answer", "")
            sources = res.get("sources", [])
            diagnostics = res.get("diagnostics", {})
            retrieved_chunks = diagnostics.get("retrieved_chunks", [])
            retrieval_latency_ms = float(diagnostics.get("retrieval_latency_ms", 0))
            total_ms = float(diagnostics.get("total_latency_ms", (time.perf_counter() - t0) * 1000.0))
        except Exception as e:
            logger.error("Pipeline failure on eval question %s: %s", item.get("id"), e)
            answer = ""
            sources = []
            diagnostics = {}
            retrieved_chunks = []
            retrieval_latency_ms = 0.0
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = type(e).__name__
            errors += 1

        context_text = " ".join(c.get("text", "") for c in retrieved_chunks)

        ret_metrics = compute_retrieval_metrics(
            sources, context_text, expected_sources, expected_keywords, retrieval_latency_ms
        )
        hit_rates.append(ret_metrics.hit_rate)
        mrrs.append(ret_metrics.reciprocal_rank)
        precisions.append(ret_metrics.precision_at_k)
        recalls.append(ret_metrics.recall_at_k)
        coverages.append(ret_metrics.keyword_coverage)
        ret_latencies.append(ret_metrics.retrieval_latency_ms)
        total_latencies.append(total_ms)

        prec, rec, f1 = compute_token_f1(answer, gold_answer)
        f1_scores.append(f1)

        # Compute faithfulness from verified passage support rather than raw keyword overlap
        citations = res.get("citations", []) if not err_msg else []
        if not citations and retrieved_chunks and answer:
            citations = [c.model_dump() for c in build_and_verify_citations(answer, retrieved_chunks)]

        if citations:
            support_scores = [
                c.get("support_score", 0.0) if isinstance(c, dict) else getattr(c, "support_score", 0.0)
                for c in citations
            ]
            faithfulness = round(max(support_scores) * 100.0, 2)
            verified_count = sum(
                1 for c in citations
                if (c.get("verified") if isinstance(c, dict) else getattr(c, "verified", False))
            )
            citation_rate = round(verified_count / len(citations), 4)
        else:
            _, support_s, _ = verify_passage_support(answer, context_text)
            faithfulness = round(support_s * 100.0, 2)
            citation_rate = 1.0 if expected_abstain else 0.0

        faithfulness_scores.append(faithfulness)
        citation_rates.append(citation_rate)

        abstention_markers = (
            "not contain",
            "does not mention",
            "cannot find",
            "not in the context",
            "no information",
            "not provided",
        )
        is_abstain = any(p in answer.lower() for p in abstention_markers)
        abstention_acc = 1.0 if (is_abstain == expected_abstain) else 0.0
        if expected_abstain:
            abstention_scores.append(abstention_acc)

        ans_metrics = AnswerMetrics(
            token_f1=f1,
            token_precision=prec,
            token_recall=rec,
            faithfulness=faithfulness,
            citation_verification_rate=citation_rate,
            abstention_accuracy=abstention_acc,
        )

        results.append(
            EvaluationItemResult(
                id=item.get("id", ""),
                question=q,
                category=item.get("category", "general"),
                retrieval=ret_metrics,
                answer=ans_metrics,
                generated_answer=answer,
                expected_answer=gold_answer,
                total_latency_ms=total_ms,
                error=err_msg,
            )
        )

    n = max(1, len(items))
    return BenchmarkRunSummary(
        total_eval_queries=len(items),
        mean_hit_rate=round(sum(hit_rates) / n, 4),
        mean_mrr=round(sum(mrrs) / n, 4),
        mean_precision_at_k=round(sum(precisions) / n, 4),
        mean_recall_at_k=round(sum(recalls) / n, 4),
        mean_keyword_coverage=round(sum(coverages) / n, 4),
        mean_retrieval_latency_ms=round(sum(ret_latencies) / n, 2),
        p50_latency_ms=compute_percentile(total_latencies, 50),
        p95_latency_ms=compute_percentile(total_latencies, 95),
        error_rate=round(errors / n, 4),
        mean_answer_f1=round(sum(f1_scores) / n, 4),
        mean_faithfulness=round(sum(faithfulness_scores) / n, 2),
        mean_citation_verification_rate=round(sum(citation_rates) / n, 4),
        mean_abstention_accuracy=(
            round(sum(abstention_scores) / len(abstention_scores), 4)
            if abstention_scores
            else None
        ),
        tested_params={
            "top_k": k,
            "llm_model": config._config_state.get("llm_model"),
            "embedding_model": config.EMBEDDING_MODEL,
            "rag_mode": config._config_state.get("rag_mode"),
            "chunk_size": config._config_state.get("chunk_size"),
            "chunk_overlap": config._config_state.get("chunk_overlap"),
        },
        items=results,
    )


# ---------- Reproducible Retrieval Strategy Comparison ----------

def compare_retrieval_methods(
    corpus_dir: Path,
    eval_path: Optional[Path] = None,
    top_k: int = 5,
    embedding_model: Optional[str] = None,
    save_report: bool = True,
) -> Dict[str, Any]:
    """
    Reproducibly benchmark dense-only, BM25-only, hybrid-RRF, and hybrid+reranker
    on a fixed corpus and reviewed evaluation set using identical top_k and chunking.
    """
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings
    from app.ingestion import chunk_documents, load_documents
    from app.rag_chain import RAGPipeline

    corpus_dir = Path(corpus_dir)
    eval_items = load_evaluation_set(eval_path)
    docs = load_documents(corpus_dir, tenant_id="eval")
    chunks = chunk_documents(docs)

    emb_name = embedding_model or config.EMBEDDING_MODEL
    embeddings = HuggingFaceEmbeddings(model_name=emb_name)

    with tempfile.TemporaryDirectory() as tmp_dir:
        vectorstore = Chroma(
            collection_name="eval_benchmark_collection",
            embedding_function=embeddings,
            persist_directory=tmp_dir,
        )
        ids = [c.metadata["chunk_id"] for c in chunks]
        vectorstore.add_documents(documents=chunks, ids=ids)

        pipeline = RAGPipeline(require_api_key=False)
        pipeline._vectorstore = vectorstore
        pipeline._cached_corpus_version = -1

        # Populate BM25 index directly from vectorstore without relying on DocumentStore version
        corpus_entries = []
        for idx, c in enumerate(chunks):
            corpus_entries.append({
                "text": c.page_content,
                "source": c.metadata["source"],
                "document_id": c.metadata.get("document_id"),
                "tenant_id": "eval",
                "page": c.metadata.get("page", 1),
                "chunk_index": c.metadata.get("chunk_index", idx),
                "chunk_id": c.metadata["chunk_id"],
                "doc_obj": c,
                "id": c.metadata["chunk_id"],
            })
        from app.rag_chain import SimpleBM25
        pipeline._corpus_cache = corpus_entries
        pipeline._bm25_instance = SimpleBM25(corpus_entries)
        pipeline._cached_corpus_version = 0

        # Ensure _build_bm25_index keeps our pre-built index during benchmark
        pipeline._build_bm25_index = lambda: None  # type: ignore[method-assign]

        configs = [
            ("dense_only", "standard", False),
            ("bm25_only", "bm25", False),
            ("hybrid_rrf", "hybrid", False),
            ("hybrid_plus_reranker", "hybrid", True),
        ]

        comparison_rows = []
        for method_name, mode, rerank in configs:
            tracemalloc.start()

            def _run(query: str, k_val: int, _mode=mode, _rerank=rerank) -> Tuple[List[str], str]:
                _, ret_chunks, _, _ = pipeline.retrieve_candidates(
                    question=query,
                    mode=_mode,
                    top_k=k_val,
                    rerank=_rerank,
                    tenant_id="eval",
                )
                srcs = [c["source"] for c in ret_chunks]
                ctx = "\n".join(c["text"] for c in ret_chunks)
                return srcs, ctx

            summary = evaluate_retrieval(_run, top_k=top_k, eval_set=eval_items)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            comparison_rows.append({
                "method": method_name,
                "top_k": top_k,
                "queries_evaluated": summary.total_eval_queries,
                "hit_rate": summary.mean_hit_rate,
                "recall_at_k": summary.mean_recall_at_k,
                "precision_at_k": summary.mean_precision_at_k,
                "mrr": summary.mean_mrr,
                "keyword_coverage": summary.mean_keyword_coverage,
                "mean_latency_ms": summary.mean_retrieval_latency_ms,
                "p50_latency_ms": summary.p50_latency_ms,
                "p95_latency_ms": summary.p95_latency_ms,
                "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
            })

    report = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": str(corpus_dir),
        "num_documents": len({c.metadata["source"] for c in chunks}),
        "num_chunks": len(chunks),
        "chunk_size": config._config_state.get("chunk_size", config.CHUNK_SIZE),
        "chunk_overlap": config._config_state.get("chunk_overlap", config.CHUNK_OVERLAP),
        "embedding_model": emb_name,
        "top_k": top_k,
        "dataset_size": len(eval_items),
        "results": comparison_rows,
    }

    if save_report:
        config.RETRIEVAL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(config.RETRIEVAL_COMPARISON_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


# ---------- Parameter Grid-Search & Benchmarking ----------

def run_parameter_grid_search(
    chunk_sizes: Optional[List[int]] = None,
    chunk_overlaps: Optional[List[int]] = None,
    embedding_models: Optional[List[str]] = None,
    top_ks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Test combinations of chunk size, overlap, and Top-K settings using inverted-index BM25
    over the evaluation corpus to evaluate chunking and K tradeoffs.
    """
    from app.rag_chain import SimpleBM25

    chunk_sizes = chunk_sizes or [300, 600, 1000]
    chunk_overlaps = chunk_overlaps or [50, 100, 150]
    embedding_models = embedding_models or ["bm25-inverted-index"]
    top_ks = top_ks or [2, 4, 6]

    eval_items = load_evaluation_set()
    corpus_files = sorted((config.BASE_DIR / "data" / "eval_corpus").glob("*.txt"))
    if not corpus_files:
        doc_path = config.DOCUMENTS_DIR / "sample_hr_policy.txt"
        corpus_files = [doc_path] if doc_path.exists() else []

    raw_docs: List[Tuple[str, str]] = []
    for p in corpus_files:
        raw_docs.append((p.name, p.read_text(encoding="utf-8")))

    benchmarks: List[Dict[str, Any]] = []

    for c_size in chunk_sizes:
        for c_overlap in chunk_overlaps:
            if c_overlap >= c_size:
                continue

            chunks = []
            for doc_name, raw_text in raw_docs:
                start = 0
                idx = 0
                while start < len(raw_text):
                    end = min(len(raw_text), start + c_size)
                    chunks.append({
                        "id": f"{doc_name}:c{idx}",
                        "source": doc_name,
                        "text": raw_text[start:end],
                    })
                    idx += 1
                    if end == len(raw_text):
                        break
                    start += c_size - c_overlap

            bm25 = SimpleBM25(chunks)
            for emb_model in embedding_models:
                for k in top_ks:
                    def _bm25_retriever(query: str, top_k_val: int, _bm=bm25, _ch=chunks) -> Tuple[List[str], str]:
                        top_pairs = _bm.search_top_k(query, k=top_k_val)
                        sources = [_ch[i]["source"] for i, sc in top_pairs if sc > 0]
                        context = "\n".join(_ch[i]["text"] for i, sc in top_pairs if sc > 0)
                        return sources, context

                    t_start = time.perf_counter()
                    summary = evaluate_retrieval(_bm25_retriever, top_k=k, eval_set=eval_items)
                    elapsed = round(time.perf_counter() - t_start, 4)

                    benchmarks.append({
                        "chunk_size": c_size,
                        "chunk_overlap": c_overlap,
                        "embedding_model": emb_model,
                        "top_k": k,
                        "num_chunks_produced": len(chunks),
                        "hit_rate": summary.mean_hit_rate,
                        "recall_at_k": summary.mean_recall_at_k,
                        "mrr": summary.mean_mrr,
                        "keyword_coverage": summary.mean_keyword_coverage,
                        "retrieval_latency_ms": summary.mean_retrieval_latency_ms,
                        "p95_latency_ms": summary.p95_latency_ms,
                        "benchmark_duration_s": elapsed,
                    })

    benchmarks.sort(
        key=lambda b: (b["hit_rate"], b["mrr"], b["keyword_coverage"], -b["retrieval_latency_ms"]),
        reverse=True,
    )

    result = {
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
        "timestamp": time.time(),
        "total_experiments": len(benchmarks),
        "best_configuration": benchmarks[0] if benchmarks else None,
        "leaderboard": benchmarks,
    }

    config.BENCHMARK_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.BENCHMARK_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result
