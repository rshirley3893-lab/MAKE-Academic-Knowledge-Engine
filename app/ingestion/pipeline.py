from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg

from app.config import get_settings
from app.db import create_db_pool
from app.ingestion.chunker import build_hierarchical_chunks
from app.ingestion.hasher import compute_sha256
from app.ingestion.parser import SUPPORTED_EXTENSIONS, DoclingParser
from app.retrieval.embedder import LocalEmbedder


@dataclass
class IngestionResult:
    status: str  # "indexed" | "skipped_duplicate" | "empty"
    document_id: int | None
    project_id: int
    sha256: str
    title: str
    file_type: str
    parent_chunks: int = 0
    child_chunks: int = 0
    used_ocr: bool = False


async def ingest_file(
    pool: asyncpg.Pool,
    parser: DoclingParser,
    embedder: LocalEmbedder,
    file_path: Path,
    project_id: int = 1,
    domain: str | None = None,
    pub_year: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> IngestionResult:
    settings = get_settings()
    file_hash = compute_sha256(file_path)
    file_type = file_path.suffix.lower().lstrip(".")

    # 1. Per-project SHA-256 duplicate guard before any parsing
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT id, title FROM documents WHERE project_id = $1 AND sha256_hash = $2",
            project_id,
            file_hash,
        )
        if existing:
            return IngestionResult(
                status="skipped_duplicate",
                document_id=int(existing["id"]),
                project_id=project_id,
                sha256=file_hash,
                title=str(existing["title"]),
                file_type=file_type,
            )

    # 2. Fast multi-format parsing & parent-packed hierarchical chunking
    parsed = await asyncio.to_thread(parser.parse, file_path)
    parents = build_hierarchical_chunks(
        parsed.sections,
        parent_min_tokens=getattr(settings, "parent_min_tokens", 550),
        parent_max_tokens=settings.parent_max_tokens,
        child_max_tokens=settings.child_max_tokens,
        child_overlap_tokens=settings.child_overlap_tokens,
    )
    if not parents:
        return IngestionResult(
            status="empty",
            document_id=None,
            project_id=project_id,
            sha256=file_hash,
            title=parsed.title,
            file_type=parsed.file_type,
            used_ocr=parsed.used_ocr,
        )

    # 3. Local 16-bit HalfVector embeddings
    flat_children = [child.content for p in parents for child in p.children]
    embeddings = await asyncio.to_thread(embedder.embed_texts, flat_children)
    metadata = {
        "num_pages": parsed.num_pages,
        "used_ocr": parsed.used_ocr,
        **(extra_metadata or {}),
    }

    # 4. Atomic PostgreSQL transaction
    async with pool.acquire() as conn:
        async with conn.transaction():
            doc_id = await conn.fetchval(
                """
                INSERT INTO documents
                    (project_id, sha256_hash, title, source_path, file_type, domain, pub_year, status, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7, 'ready', $8::jsonb)
                ON CONFLICT (project_id, sha256_hash) DO NOTHING
                RETURNING id
                """,
                project_id,
                file_hash,
                parsed.title,
                str(file_path),
                parsed.file_type,
                domain,
                pub_year,
                json.dumps(metadata),
            )
            if doc_id is None:
                existing_id = await conn.fetchval(
                    "SELECT id FROM documents WHERE project_id = $1 AND sha256_hash = $2",
                    project_id,
                    file_hash,
                )
                return IngestionResult(
                    status="skipped_duplicate",
                    document_id=int(existing_id),
                    project_id=project_id,
                    sha256=file_hash,
                    title=parsed.title,
                    file_type=parsed.file_type,
                )

            emb_cursor = 0
            child_rows: list[tuple[int, int, int, int, str, Any]] = []
            for p in parents:
                parent_id = await conn.fetchval(
                    """
                    INSERT INTO parent_chunks
                        (project_id, document_id, section_title, page_start, page_end, content, token_count, bbox_provenance)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
                    RETURNING id
                    """,
                    project_id,
                    doc_id,
                    p.section_title,
                    p.page_start,
                    p.page_end,
                    p.content,
                    p.token_count,
                    json.dumps(p.bbox_provenance),
                )
                for child in p.children:
                    child_rows.append(
                        (
                            project_id,
                            int(parent_id),
                            int(doc_id),
                            child.chunk_index,
                            child.content,
                            embeddings[emb_cursor],
                        )
                    )
                    emb_cursor += 1

            await conn.executemany(
                """
                INSERT INTO child_chunks (project_id, parent_id, document_id, chunk_index, content, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                child_rows,
            )

    return IngestionResult(
        status="indexed",
        document_id=int(doc_id),
        project_id=project_id,
        sha256=file_hash,
        title=parsed.title,
        file_type=parsed.file_type,
        parent_chunks=len(parents),
        child_chunks=len(flat_children),
        used_ocr=parsed.used_ocr,
    )


# Backward-compatible alias
ingest_pdf = ingest_file


async def _cli_main(target: Path, project_id: int, domain: str | None) -> None:
    pool = await create_db_pool()
    parser = DoclingParser()
    embedder = LocalEmbedder()

    files = (
        [target]
        if target.is_file()
        else sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    )
    if not files:
        print(f"No supported files found in {target}")
        await pool.close()
        return

    try:
        for file_path in files:
            inferred_domain = domain or (
                file_path.parent.name if file_path.parent != target else None
            )
            res = await ingest_file(
                pool, parser, embedder, file_path, project_id=project_id, domain=inferred_domain
            )
            print(
                f"[{res.status.upper()}] ({res.file_type}) {file_path.name} -> "
                f"doc_id={res.document_id} (parents={res.parent_chunks}, children={res.child_chunks}, ocr={res.used_ocr})"
            )
    finally:
        await pool.close()


if __name__ == "__main__":
    argp = argparse.ArgumentParser(description="Batch-ingest multi-format academic files into PostgreSQL pgvector.")
    argp.add_argument("--path", default="data/raw_pdfs", help="File or directory path")
    argp.add_argument("--project-id", type=int, default=1, help="Target project workspace ID")
    argp.add_argument("--domain", default=None, help="Optional domain tag")
    ns = argp.parse_args()
    asyncio.run(_cli_main(Path(ns.path), ns.project_id, ns.domain))
