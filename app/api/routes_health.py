from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check(request: Request) -> dict:
    pool = request.app.state.db_pool
    async with pool.acquire() as conn:
        counts = await conn.fetchrow(
            """
            SELECT
                (SELECT COUNT(*) FROM projects) AS projects,
                (SELECT COUNT(*) FROM documents) AS documents,
                (SELECT COUNT(*) FROM parent_chunks) AS parent_chunks,
                (SELECT COUNT(*) FROM child_chunks) AS child_chunks
            """
        )
    return {
        "status": "ok",
        "database": "connected",
        "stats": dict(counts),
    }
