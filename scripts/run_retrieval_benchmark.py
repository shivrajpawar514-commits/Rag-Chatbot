"""
Reproducible Retrieval Comparison & BM25 Scalability Benchmark Script.

Runs:
1. Retrieval method comparison across dense_only, bm25_only, hybrid_rrf, and hybrid_plus_reranker
   on data/eval_corpus/ with data/evaluation_set.json at top_k=5.
2. BM25 inverted-index scaling benchmark at 100, 1000, 5000, and 10000 chunks.
"""

from pathlib import Path
import json
import sys
import time
import tracemalloc

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import config
from app.evaluation import compare_retrieval_methods, compute_percentile, run_parameter_grid_search
from app.rag_chain import SimpleBM25


def benchmark_bm25_scaling() -> list:
    sample_phrases = [
        "remote work policy probationary period stipend laptop hardware",
        "wireguard vpn multi factor authentication hardware token encryption",
        "hotel lodging cap per diem meal reimbursement mileage rate",
        "parental leave tenure bereavement jury duty retirement match",
        "pull request peer approval deployment window rollback health endpoint",
    ]
    queries = [
        "probationary period remote work",
        "wireguard vpn encryption",
        "mileage rate per diem",
        "parental leave tenure",
        "deployment window rollback",
    ]

    scaling_rows = []
    for size in (100, 1000, 5000, 10000):
        corpus = [
            {
                "id": f"chunk_{i}",
                "text": f"Document section {i}: {sample_phrases[i % len(sample_phrases)]} policy clause {i % 97}.",
            }
            for i in range(size)
        ]
        tracemalloc.start()
        t_build = time.perf_counter()
        bm25 = SimpleBM25(corpus)
        build_ms = round((time.perf_counter() - t_build) * 1000.0, 2)

        latencies = []
        for q in queries * 4:
            t0 = time.perf_counter()
            bm25.search_top_k(q, k=5)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        scaling_rows.append({
            "corpus_chunks": size,
            "index_build_ms": build_ms,
            "p50_query_ms": compute_percentile(latencies, 50),
            "p95_query_ms": compute_percentile(latencies, 95),
            "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        })
    return scaling_rows


def main() -> None:
    corpus_dir = config.BASE_DIR / "data" / "eval_corpus"
    report = compare_retrieval_methods(
        corpus_dir=corpus_dir,
        eval_path=config.EVALUATION_SET_PATH,
        top_k=5,
        save_report=True,
    )
    report["bm25_scaling"] = benchmark_bm25_scaling()
    with open(config.RETRIEVAL_COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    run_parameter_grid_search(
        chunk_sizes=[300, 600, 1000],
        chunk_overlaps=[50, 100, 150],
        embedding_models=["bm25-inverted-index"],
        top_ks=[2, 4, 6],
    )

    print("=== Retrieval Strategy Comparison (top_k=5) ===")
    for row in report["results"]:
        print(
            f"{row['method']:22s} | Recall@5={row['recall_at_k']:.4f} | "
            f"MRR={row['mrr']:.4f} | P@5={row['precision_at_k']:.4f} | "
            f"p50={row['p50_latency_ms']}ms | p95={row['p95_latency_ms']}ms | "
            f"mem={row['peak_memory_mb']}MB"
        )
    print("\n=== BM25 Inverted-Index Scaling ===")
    for s in report["bm25_scaling"]:
        print(
            f"chunks={s['corpus_chunks']:5d} | build={s['index_build_ms']}ms | "
            f"p50={s['p50_query_ms']}ms | p95={s['p95_query_ms']}ms | mem={s['peak_memory_mb']}MB"
        )


if __name__ == "__main__":
    main()
