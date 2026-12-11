#!/usr/bin/env python3
"""
Benchmark Dense-Only pgvector vs. SQL RRF vs. SQL RRF + Cross-Encoder Reranking.

Metrics:
  - Recall@K (default K=5)
  - MRR@K (Mean Reciprocal Rank at K)
  - Median (p50) & p95 latency in milliseconds (separated into retrieval-only and end-to-end)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import asyncpg
import numpy as np
from pgvector import HalfVector
from pgvector.asyncpg import register_vector
from sentence_transformers import CrossEncoder, SentenceTransformer


# ---------------------------------------------------------------------------
# SQL Queries (aligned with db/init.sql: documents, parent_chunks, child_chunks)
# ---------------------------------------------------------------------------

DENSE_ONLY_SQL = """
WITH dense_hits AS (
    SELECT
        c.id AS child_id,
        c.parent_id,
        (c.embedding <=> $1::halfvec(1024)) AS distance
    FROM child_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.project_id = $2
      AND d.status = 'ready'
      AND ($3::text IS NULL OR d.domain = $3)
    ORDER BY c.embedding <=> $1::halfvec(1024)
    LIMIT $4
)
SELECT
    h.child_id,
    h.parent_id,
    (1.0 - h.distance) AS score,
    c.content AS child_text,
    p.content AS parent_text,
    p.section_title,
    p.page_start,
    p.page_end,
    d.title AS doc_title
FROM dense_hits h
JOIN child_chunks c ON c.id = h.child_id
JOIN parent_chunks p ON p.id = h.parent_id
JOIN documents d ON d.id = p.document_id
ORDER BY h.distance ASC;
"""

SQL_RRF_QUERY = """
WITH semantic_search AS (
    SELECT
        c.id AS child_id,
        c.parent_id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::halfvec(1024)) AS sem_rank
    FROM child_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.project_id = $3
      AND d.status = 'ready'
      AND ($4::text IS NULL OR d.domain = $4)
    ORDER BY c.embedding <=> $1::halfvec(1024)
    LIMIT $5
),
lexical_search AS (
    SELECT
        c.id AS child_id,
        c.parent_id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', $2)) DESC
        ) AS lex_rank
    FROM child_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.project_id = $3
      AND d.status = 'ready'
      AND c.tsv @@ websearch_to_tsquery('english', $2)
      AND ($4::text IS NULL OR d.domain = $4)
    ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', $2)) DESC
    LIMIT $5
),
rrf_fused AS (
    SELECT
        COALESCE(s.child_id, l.child_id) AS child_id,
        COALESCE(s.parent_id, l.parent_id) AS parent_id,
        COALESCE(1.0 / ($6::double precision + s.sem_rank), 0.0) +
        COALESCE(1.0 / ($6::double precision + l.lex_rank), 0.0) AS rrf_score
    FROM semantic_search s
    FULL OUTER JOIN lexical_search l ON s.child_id = l.child_id
)
SELECT
    r.child_id,
    r.parent_id,
    r.rrf_score AS score,
    c.content AS child_text,
    p.content AS parent_text,
    p.section_title,
    p.page_start,
    p.page_end,
    d.title AS doc_title
FROM rrf_fused r
JOIN child_chunks c ON c.id = r.child_id
JOIN parent_chunks p ON p.id = r.parent_id
JOIN documents d ON d.id = p.document_id
ORDER BY r.rrf_score DESC
LIMIT $7;
"""


# ---------------------------------------------------------------------------
# Data Structures & Relevance Matching
# ---------------------------------------------------------------------------

@dataclass
class QuerySample:
    id: str
    query: str
    domain: str | None = None
    relevant_parent_ids: list[int] | None = None
    relevant_targets: list[dict[str, Any]] | None = None


@dataclass
class PipelineMetrics:
    name: str
    recall_at_k: float
    mrr_at_k: float
    p50_total_ms: float
    p95_total_ms: float
    p50_retrieval_only_ms: float
    p95_retrieval_only_ms: float


def load_dataset(path: Path) -> list[QuerySample]:
    samples: list[QuerySample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not obj.get("relevant_parent_ids") and not obj.get("relevant_targets"):
                raise ValueError(
                    f"Line {line_no} ({obj.get('id')}): specify relevant_parent_ids or relevant_targets."
                )
            samples.append(
                QuerySample(
                    id=str(obj.get("id", f"q{line_no:02d}")),
                    query=obj["query"],
                    domain=obj.get("domain"),
                    relevant_parent_ids=obj.get("relevant_parent_ids"),
                    relevant_targets=obj.get("relevant_targets"),
                )
            )
    if not samples:
        raise ValueError(f"No valid evaluation samples found in {path}")
    return samples


def dedupe_by_parent(rows: list[asyncpg.Record], limit: int) -> list[dict[str, Any]]:
    """Preserve rank order while keeping the highest-ranked child per unique parent section."""
    seen: set[int] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        pid = int(row["parent_id"])
        if pid in seen:
            continue
        seen.add(pid)
        unique.append(dict(row))
        if len(unique) >= limit:
            break
    return unique


def matches_target(candidate: dict[str, Any], target: dict[str, Any]) -> bool:
    doc_substr = target.get("doc_title_contains")
    if doc_substr and doc_substr.lower() not in (candidate.get("doc_title") or "").lower():
        return False

    page = target.get("page")
    if page is not None:
        p_start = candidate.get("page_start")
        p_end = candidate.get("page_end") or p_start
        if p_start is None or not (p_start <= page <= p_end):
            return False

    terms = target.get("required_terms") or []
    if terms:
        haystack = (candidate.get("parent_text") or "").lower()
        if not all(term.lower() in haystack for term in terms):
            return False

    return True


def score_ranking(
    sample: QuerySample, ranked_parents: list[dict[str, Any]], k: int
) -> tuple[float, float]:
    """Return (Recall@k, ReciprocalRank@k) for a single query."""
    top_k = ranked_parents[:k]
    if not top_k:
        return 0.0, 0.0

    # Mode 1: Exact parent_id ground truth
    if sample.relevant_parent_ids:
        target_ids = set(sample.relevant_parent_ids)
        retrieved_ids = [int(c["parent_id"]) for c in top_k]
        hits = sum(1 for tid in target_ids if tid in retrieved_ids)
        recall = hits / len(target_ids)
        rr = 0.0
        for rank, pid in enumerate(retrieved_ids, start=1):
            if pid in target_ids:
                rr = 1.0 / rank
                break
        return recall, rr

    # Mode 2: Rule-based document/page/term ground truth
    targets = sample.relevant_targets or []
    matched_targets = sum(
        1 for t in targets if any(matches_target(cand, t) for cand in top_k)
    )
    recall = matched_targets / len(targets)

    rr = 0.0
    for rank, cand in enumerate(top_k, start=1):
        if any(matches_target(cand, t) for t in targets):
            rr = 1.0 / rank
            break
    return recall, rr


# ---------------------------------------------------------------------------
# Retrieval Pipelines
# ---------------------------------------------------------------------------

async def run_dense_only(
    pool: asyncpg.Pool,
    query_vec: HalfVector,
    project_id: int,
    domain: str | None,
    ef_search: int,
    fetch_k: int,
    top_k: int,
) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            await conn.execute("SELECT set_config('hnsw.ef_search', $1, true)", str(ef_search))
            rows = await conn.fetch(DENSE_ONLY_SQL, query_vec, project_id, domain, fetch_k)
    return dedupe_by_parent(rows, limit=top_k)


async def run_sql_rrf(
    pool: asyncpg.Pool,
    query_vec: HalfVector,
    query_text: str,
    project_id: int,
    domain: str | None,
    ef_search: int,
    branch_k: int,
    rrf_k: int,
    fused_limit: int,
    parent_limit: int,
) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            await conn.execute("SELECT set_config('hnsw.ef_search', $1, true)", str(ef_search))
            rows = await conn.fetch(
                SQL_RRF_QUERY,
                query_vec,
                query_text,
                project_id,
                domain,
                branch_k,
                rrf_k,
                fused_limit,
            )
    return dedupe_by_parent(rows, limit=parent_limit)


def rerank_candidates(
    reranker: CrossEncoder,
    query_text: str,
    candidates: list[dict[str, Any]],
    text_field: str,
    top_k: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    pairs = [(query_text, cand[text_field]) for cand in candidates]
    scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scored = []
    for cand, score in zip(candidates, scores):
        enriched = dict(cand)
        enriched["rerank_score"] = float(score)
        scored.append(enriched)
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------------------
# Benchmark Harness
# ---------------------------------------------------------------------------

def percentile_ms(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0


async def evaluate(args: argparse.Namespace) -> None:
    samples = load_dataset(Path(args.dataset))
    print(f"Loaded {len(samples)} queries from {args.dataset}")

    print(f"Loading embedding model: {args.embed_model}")
    embedder = SentenceTransformer(args.embed_model, device=args.device)

    print(f"Loading cross-encoder reranker: {args.rerank_model}")
    reranker = CrossEncoder(
        args.rerank_model,
        max_length=args.rerank_max_len,
        device=args.device,
    )

    async def init_conn(conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    pool = await asyncpg.create_pool(
        dsn=args.db_url,
        min_size=1,
        max_size=4,
        init=init_conn,
    )

    try:
        # 1. Warmup pass (populates Postgres shared_buffers + PyTorch/ONNX kernels)
        print("Running warmup pass...")
        warm_q = samples[0]
        warm_emb = embedder.encode(warm_q.query, normalize_embeddings=True)
        warm_hv = HalfVector(warm_emb.tolist())
        await run_dense_only(
            pool, warm_hv, args.project_id, warm_q.domain, args.ef_search, args.branch_k, args.top_k
        )
        warm_rrf = await run_sql_rrf(
            pool,
            warm_hv,
            warm_q.query,
            args.project_id,
            warm_q.domain,
            args.ef_search,
            args.branch_k,
            args.rrf_k,
            args.rrf_candidates,
            args.rerank_pool,
        )
        rerank_candidates(
            reranker, warm_q.query, warm_rrf, args.rerank_field, args.top_k, args.rerank_batch_size
        )

        # 2. Timed evaluation loop
        buckets: dict[str, dict[str, list[float]]] = {
            name: {"recall": [], "mrr": [], "total_ms": [], "retrieval_ms": []}
            for name in ("dense_only", "sql_rrf", "sql_rrf_rerank")
        }
        per_query_logs: list[dict[str, Any]] = []

        for sample in samples:
            # Measure query embedding once per repeat cycle for realistic end-to-end timing
            embed_times: list[float] = []
            dense_times: list[float] = []
            rrf_times: list[float] = []
            rerank_total_times: list[float] = []

            dense_out: list[dict[str, Any]] = []
            rrf_out: list[dict[str, Any]] = []
            rerank_out: list[dict[str, Any]] = []

            for _ in range(args.repeats):
                t0 = time.perf_counter()
                emb = embedder.encode(sample.query, normalize_embeddings=True)
                hv = HalfVector(emb.tolist())
                embed_ms = (time.perf_counter() - t0) * 1000.0
                embed_times.append(embed_ms)

                # Pipeline A: Dense-Only pgvector HNSW
                t1 = time.perf_counter()
                dense_out = await run_dense_only(
                    pool, hv, args.project_id, sample.domain, args.ef_search, args.branch_k, args.top_k
                )
                dense_times.append((time.perf_counter() - t1) * 1000.0)

                # Pipeline B: Single-Query SQL RRF
                t2 = time.perf_counter()
                rrf_candidates = await run_sql_rrf(
                    pool,
                    hv,
                    sample.query,
                    args.project_id,
                    sample.domain,
                    args.ef_search,
                    args.branch_k,
                    args.rrf_k,
                    args.rrf_candidates,
                    args.rerank_pool,
                )
                rrf_ms = (time.perf_counter() - t2) * 1000.0
                rrf_out = rrf_candidates[: args.top_k]
                rrf_times.append(rrf_ms)

                # Pipeline C: SQL RRF + Local Cross-Encoder Reranking
                t3 = time.perf_counter()
                rerank_out = rerank_candidates(
                    reranker,
                    sample.query,
                    rrf_candidates,
                    args.rerank_field,
                    args.top_k,
                    args.rerank_batch_size,
                )
                rerank_ms = (time.perf_counter() - t3) * 1000.0
                rerank_total_times.append(rrf_ms + rerank_ms)

            med_embed = statistics.median(embed_times)
            med_dense = statistics.median(dense_times)
            med_rrf = statistics.median(rrf_times)
            med_rerank = statistics.median(rerank_total_times)

            d_rec, d_mrr = score_ranking(sample, dense_out, args.top_k)
            r_rec, r_mrr = score_ranking(sample, rrf_out, args.top_k)
            x_rec, x_mrr = score_ranking(sample, rerank_out, args.top_k)

            for key, rec, mrr, ret_ms in (
                ("dense_only", d_rec, d_mrr, med_dense),
                ("sql_rrf", r_rec, r_mrr, med_rrf),
                ("sql_rrf_rerank", x_rec, x_mrr, med_rerank),
            ):
                buckets[key]["recall"].append(rec)
                buckets[key]["mrr"].append(mrr)
                buckets[key]["retrieval_ms"].append(ret_ms)
                buckets[key]["total_ms"].append(med_embed + ret_ms)

            per_query_logs.append(
                {
                    "id": sample.id,
                    "query": sample.query,
                    "dense_only": {
                        "recall": d_rec,
                        "mrr": d_mrr,
                        "top_parent_ids": [c["parent_id"] for c in dense_out],
                    },
                    "sql_rrf": {
                        "recall": r_rec,
                        "mrr": r_mrr,
                        "top_parent_ids": [c["parent_id"] for c in rrf_out],
                    },
                    "sql_rrf_rerank": {
                        "recall": x_rec,
                        "mrr": x_mrr,
                        "top_parent_ids": [c["parent_id"] for c in rerank_out],
                    },
                }
            )

        # 3. Aggregate & Print Summary
        summaries: dict[str, PipelineMetrics] = {}
        labels = {
            "dense_only": "Dense-Only (pgvector HNSW)",
            "sql_rrf": "SQL Hybrid RRF (HNSW + GIN)",
            "sql_rrf_rerank": "SQL RRF + Cross-Encoder Rerank",
        }
        for key, data in buckets.items():
            summaries[key] = PipelineMetrics(
                name=labels[key],
                recall_at_k=float(np.mean(data["recall"])),
                mrr_at_k=float(np.mean(data["mrr"])),
                p50_total_ms=percentile_ms(data["total_ms"], 50),
                p95_total_ms=percentile_ms(data["total_ms"], 95),
                p50_retrieval_only_ms=percentile_ms(data["retrieval_ms"], 50),
                p95_retrieval_only_ms=percentile_ms(data["retrieval_ms"], 95),
            )

        print("\n" + "=" * 96)
        print(
            f"{'Pipeline':<34} | {'Recall@' + str(args.top_k):>8} | {'MRR@' + str(args.top_k):>7} "
            f"| {'Ret p50':>9} | {'E2E p50':>9} | {'E2E p95':>9}"
        )
        print("-" * 96)
        for key in ("dense_only", "sql_rrf", "sql_rrf_rerank"):
            m = summaries[key]
            print(
                f"{m.name:<34} | {m.recall_at_k:>7.2%} | {m.mrr_at_k:>7.4f} "
                f"| {m.p50_retrieval_only_ms:>7.1f}ms | {m.p50_total_ms:>7.1f}ms | {m.p95_total_ms:>7.1f}ms"
            )
        print("=" * 96)

        # Relative lift over Dense-Only baseline for XYZ resume bullets
        base = summaries["dense_only"]
        best = summaries["sql_rrf_rerank"]
        rrf_m = summaries["sql_rrf"]

        def rel_lift(new_val: float, old_val: float) -> float:
            return ((new_val - old_val) / old_val * 100.0) if old_val > 0 else 0.0

        print("\nRelative Gain vs. Dense-Only Baseline:")
        print(
            f"  SQL RRF:          Recall@{args.top_k} {rel_lift(rrf_m.recall_at_k, base.recall_at_k):+.2f}% "
            f"| MRR@{args.top_k} {rel_lift(rrf_m.mrr_at_k, base.mrr_at_k):+.2f}% "
            f"| Retrieval p50 {rrf_m.p50_retrieval_only_ms:.1f} ms"
        )
        print(
            f"  SQL RRF + Rerank: Recall@{args.top_k} {rel_lift(best.recall_at_k, base.recall_at_k):+.2f}% "
            f"| MRR@{args.top_k} {rel_lift(best.mrr_at_k, base.mrr_at_k):+.2f}% "
            f"| End-to-End p50 {best.p50_total_ms:.1f} ms"
        )

        # Save JSON audit report
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": vars(args),
            "num_queries": len(samples),
            "summary": {k: asdict(v) for k, v in summaries.items()},
            "relative_lift_pct": {
                "sql_rrf_vs_dense": {
                    "recall": rel_lift(rrf_m.recall_at_k, base.recall_at_k),
                    "mrr": rel_lift(rrf_m.mrr_at_k, base.mrr_at_k),
                },
                "sql_rrf_rerank_vs_dense": {
                    "recall": rel_lift(best.recall_at_k, base.recall_at_k),
                    "mrr": rel_lift(best.mrr_at_k, base.mrr_at_k),
                },
            },
            "per_query": per_query_logs,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full per-query benchmark report to: {out_path}")

    finally:
        await pool.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark pgvector RAG retrieval pipelines.")
    parser.add_argument("--dataset", default="eval/golden_qa.jsonl", help="Path to golden JSONL file")
    parser.add_argument("--project-id", type=int, default=1, help="Target project workspace ID")
    parser.add_argument(
        "--db-url",
        default=os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ake"),
        help="PostgreSQL connection DSN",
    )
    parser.add_argument("--embed-model", default="BAAI/bge-m3", help="Local sentence-transformers model")
    parser.add_argument(
        "--rerank-model",
        default="Alibaba-NLP/gte-reranker-modernbert-base",
        help="Local cross-encoder reranker",
    )
    parser.add_argument("--device", default="cpu", help="Inference device (cpu or cuda)")
    parser.add_argument("--top-k", type=int, default=5, help="Evaluation cutoff K for Recall@K and MRR@K")
    parser.add_argument("--branch-k", type=int, default=40, help="Candidates per SQL search branch")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant")
    parser.add_argument("--rrf-candidates", type=int, default=40, help="Child rows returned by SQL RRF")
    parser.add_argument("--rerank-pool", type=int, default=20, help="Unique parents passed to reranker")
    parser.add_argument(
        "--rerank-field",
        choices=("parent_text", "child_text"),
        default="parent_text",
        help="Text span scored by cross-encoder (child_text is faster on CPU)",
    )
    parser.add_argument("--rerank-max-len", type=int, default=2048, help="Max token length for reranker")
    parser.add_argument("--rerank-batch-size", type=int, default=8, help="Cross-encoder batch size")
    parser.add_argument("--ef-search", type=int, default=80, help="pgvector HNSW ef_search")
    parser.add_argument("--repeats", type=int, default=3, help="Timed passes per query for stable median")
    parser.add_argument(
        "--output", default="eval/results/benchmark_report.json", help="JSON report output path"
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(evaluate(parse_args()))