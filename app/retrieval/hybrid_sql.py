from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import asyncpg
from pgvector import HalfVector


PROJECT_SQL_RRF = """
WITH semantic_search AS (
    SELECT
        c.id AS child_id,
        c.parent_id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::halfvec(1024)) AS sem_rank
    FROM child_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.project_id = $3
      AND d.status = 'ready'
      AND ($4::bigint[] IS NULL OR c.document_id = ANY($4::bigint[]))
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
      AND ($4::bigint[] IS NULL OR c.document_id = ANY($4::bigint[]))
    ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', $2)) DESC
    LIMIT $5
),
rrf_fused AS (
    SELECT
        COALESCE(s.child_id, l.child_id) AS child_id,
        COALESCE(s.parent_id, l.parent_id) AS parent_id,
        COALESCE(1.0 / ($6::double precision + s.sem_rank), 0.0) +
        COALESCE(1.0 / ($6::double precision + l.lex_rank), 0.0) AS rrf_score,
        s.sem_rank,
        l.lex_rank
    FROM semantic_search s
    FULL OUTER JOIN lexical_search l ON s.child_id = l.child_id
)
SELECT
    r.child_id,
    r.parent_id,
    p.document_id,
    r.rrf_score,
    r.sem_rank,
    r.lex_rank,
    c.content AS child_text,
    p.content AS parent_text,
    p.section_title,
    p.page_start,
    p.page_end,
    d.title AS doc_title,
    d.file_type
FROM rrf_fused r
JOIN child_chunks c ON c.id = r.child_id
JOIN parent_chunks p ON p.id = r.parent_id
JOIN documents d ON d.id = p.document_id
ORDER BY r.rrf_score DESC
LIMIT $7;
"""

CONFLICT_CHECK_SQL = """
SELECT
    e1.canonical_name AS source_entity,
    ke.stance,
    e2.canonical_name AS target_entity,
    ke.child_chunk_id,
    ke.confidence
FROM kg_edges ke
JOIN kg_entities e1 ON e1.id = ke.src_entity_id
JOIN kg_entities e2 ON e2.id = ke.dst_entity_id
WHERE ke.project_id = $1
  AND ke.child_chunk_id = ANY($2::bigint[])
ORDER BY ke.confidence DESC
LIMIT 20;
"""


@dataclass
class RetrievedContext:
    child_id: int
    parent_id: int
    document_id: int
    doc_title: str
    file_type: str
    section_title: str
    page_start: int
    page_end: int
    child_text: str
    parent_text: str
    rrf_score: float
    rerank_score: float | None = None

    def to_citation(self, index: int) -> dict[str, Any]:
        page_label = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        return {
            "index": index,
            "document_id": self.document_id,
            "parent_id": self.parent_id,
            "doc_title": self.doc_title,
            "file_type": self.file_type,
            "section_title": self.section_title,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "page_label": page_label,
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "excerpt": self.child_text[:320],
        }


async def hybrid_rrf_search(
    pool: asyncpg.Pool,
    query_vec: HalfVector,
    query_text: str,
    project_id: int,
    selected_doc_ids: list[int] | None = None,
    ef_search: int = 80,
    branch_k: int = 40,
    rrf_k: int = 60,
    fused_limit: int = 40,
    max_parents: int = 18,
) -> tuple[list[RetrievedContext], list[dict[str, Any]]]:
    doc_filter = selected_doc_ids if selected_doc_ids else None

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            await conn.execute("SELECT set_config('hnsw.ef_search', $1, true)", str(ef_search))
            rows = await conn.fetch(
                PROJECT_SQL_RRF,
                query_vec,
                query_text,
                project_id,
                doc_filter,
                branch_k,
                rrf_k,
                fused_limit,
            )

        # Deduplicate child hits to unique parent sections while preserving rank order
        seen_parents: set[int] = set()
        contexts: list[RetrievedContext] = []
        child_ids: list[int] = []
        for row in rows:
            pid = int(row["parent_id"])
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            child_ids.append(int(row["child_id"]))
            contexts.append(
                RetrievedContext(
                    child_id=int(row["child_id"]),
                    parent_id=pid,
                    document_id=int(row["document_id"]),
                    doc_title=str(row["doc_title"]),
                    file_type=str(row["file_type"]),
                    section_title=str(row["section_title"] or "Section"),
                    page_start=int(row["page_start"] or 1),
                    page_end=int(row["page_end"] or row["page_start"] or 1),
                    child_text=str(row["child_text"]),
                    parent_text=str(row["parent_text"]),
                    rrf_score=float(row["rrf_score"]),
                )
            )
            if len(contexts) >= max_parents:
                break

        # Surface any epistemic graph edges attached to retrieved chunks
        kg_signals: list[dict[str, Any]] = []
        if child_ids:
            edge_rows = await conn.fetch(CONFLICT_CHECK_SQL, project_id, child_ids)
            kg_signals = [dict(r) for r in edge_rows]

    return contexts, kg_signals
