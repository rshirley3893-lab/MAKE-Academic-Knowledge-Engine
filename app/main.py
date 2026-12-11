from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_projects import router as projects_router
from app.api.routes_query import router as query_router
from app.db import create_db_pool
from app.generation.synthesizer import StudioSynthesizer
from app.ingestion.parser import DoclingParser
from app.retrieval.embedder import LocalEmbedder
from app.retrieval.reranker import LocalReranker

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_pool = await create_db_pool()
    app.state.embedder = LocalEmbedder()
    app.state.reranker = LocalReranker()
    app.state.parser = DoclingParser()
    app.state.synthesizer = StudioSynthesizer()
    app.state.ingest_jobs = {}
    try:
        yield
    finally:
        await app.state.db_pool.close()


app = FastAPI(
    title="MAKE — My Academic Knowledge Engine",
    version="1.0.0",
    description="Project-scoped Hybrid RAG (PostgreSQL pgvector + SQL RRF + Cross-Encoder Reranker + 6 Study Modes).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(projects_router)
app.include_router(ingest_router)
app.include_router(query_router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_studio() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
