from __future__ import annotations

import asyncpg
from pgvector.asyncpg import register_vector

from app.config import get_settings


async def _init_connection(conn: asyncpg.Connection) -> None:
    await register_vector(conn)


async def create_db_pool(dsn: str | None = None) -> asyncpg.Pool:
    settings = get_settings()
    return await asyncpg.create_pool(
        dsn=dsn or settings.database_url,
        min_size=2,
        max_size=10,
        init=_init_connection,
    )
