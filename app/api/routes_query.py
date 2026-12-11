from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app.generation.exporter import export_docx, export_markdown, export_pdf
from app.retrieval.hybrid_sql import hybrid_rrf_search

router = APIRouter(prefix="/api", tags=["Studio Query & Export"])

StudioMode = Literal["chat", "document", "summary", "qa_bank", "test_paper", "teach"]


class StudioQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: StudioMode = "chat"
    session_id: int | None = None
    selected_doc_ids: list[int] | None = None
    top_k: int = Field(default=6, ge=1, le=15)
    use_reranker: bool = True
    private_mode: bool = False
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    custom_options: dict[str, Any] | None = None


class ExportRequest(BaseModel):
    title: str = Field(default="Academic Knowledge Studio Output", min_length=1)
    content: str = Field(..., min_length=1)
    format: Literal["docx", "pdf", "md"] = "docx"
    citations: list[dict[str, Any]] | None = None
    diagrams: list[str | None] | None = None


async def _load_project_and_history(
    pool: Any,
    project_id: int,
    session_id: int | None,
) -> tuple[str, list[dict[str, str]]]:
    """Read-only validation so failed LLM calls never create orphaned sessions."""
    async with pool.acquire() as conn:
        project = await conn.fetchrow(
            "SELECT id, system_instructions FROM projects WHERE id = $1", project_id
        )
        if not project:
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found")

        history: list[dict[str, str]] = []
        if session_id is not None:
            owner = await conn.fetchval(
                "SELECT project_id FROM chat_sessions WHERE id = $1", session_id
            )
            if owner != project_id:
                raise HTTPException(status_code=404, detail="Session not found in project")
            rows = await conn.fetch(
                """
                SELECT role, content FROM chat_messages
                WHERE session_id = $1
                ORDER BY created_at ASC, id ASC
                """,
                session_id,
            )
            history = [{"role": r["role"], "content": r["content"]} for r in rows]

    return str(project["system_instructions"] or ""), history


async def _persist_turn_atomically(
    pool: Any,
    project_id: int,
    payload: StudioQueryRequest,
    answer: str,
    citations: list[dict[str, Any]],
    assistant_meta: dict[str, Any],
) -> int:
    """Create session (if new) and save both user + assistant messages in one transaction."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            session_id = payload.session_id
            if session_id is None:
                session_id = int(
                    await conn.fetchval(
                        """
                        INSERT INTO chat_sessions (project_id, title, mode, selected_doc_ids)
                        VALUES ($1, $2, $3, $4)
                        RETURNING id
                        """,
                        project_id,
                        payload.query[:72],
                        payload.mode,
                        payload.selected_doc_ids,
                    )
                )
            else:
                await conn.execute(
                    "UPDATE chat_sessions SET updated_at = now() WHERE id = $1",
                    session_id,
                )

            await conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, metadata)
                VALUES ($1, 'user', $2, $3::jsonb)
                """,
                session_id,
                payload.query,
                json.dumps({"mode": payload.mode}),
            )
            await conn.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, citations, metadata)
                VALUES ($1, 'assistant', $2, $3::jsonb, $4::jsonb)
                """,
                session_id,
                answer,
                json.dumps(citations),
                json.dumps(assistant_meta),
            )
    return session_id


@router.post("/projects/{project_id}/query")
async def studio_query(
    project_id: int, payload: StudioQueryRequest, request: Request
) -> dict:
    t0 = time.perf_counter()
    state = request.app.state
    project_instructions, history = await _load_project_and_history(
        state.db_pool, project_id, payload.session_id
    )

    # 1. Embed query locally
    query_vec = await asyncio.to_thread(state.embedder.embed_query, payload.query)

    effective_top_k = max(payload.top_k, 10) if payload.mode == "document" else payload.top_k
    candidate_pool = max(14, effective_top_k + 4) if payload.use_reranker else effective_top_k

    # 2. Single-query SQL RRF over project sources
    candidates, kg_signals = await hybrid_rrf_search(
        pool=state.db_pool,
        query_vec=query_vec,
        query_text=payload.query,
        project_id=project_id,
        selected_doc_ids=payload.selected_doc_ids,
        max_parents=candidate_pool,
    )

    # 3. Local cross-encoder reranking
    if payload.use_reranker and candidates:
        ranked = await asyncio.to_thread(
            state.reranker.rerank, payload.query, candidates, effective_top_k
        )
    else:
        ranked = candidates[:effective_top_k]

    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 4. Mode-specific synthesis (with automatic Gemini retry -> Groq failover)
    try:
        result = await state.synthesizer.generate(
            mode=payload.mode,
            user_query=payload.query,
            contexts=ranked,
            history=history,
            project_instructions=project_instructions,
            custom_options=payload.custom_options,
            kg_signals=kg_signals,
            private_mode=payload.private_mode,
            temperature=payload.temperature,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 5. Atomic session + message persistence (only reached on success)
    session_id = await _persist_turn_atomically(
        pool=state.db_pool,
        project_id=project_id,
        payload=payload,
        answer=result.answer,
        citations=result.citations,
        assistant_meta={
            "mode": payload.mode,
            "provider": result.provider,
            "model": result.model,
            "retrieval_ms": retrieval_ms,
            "total_ms": total_ms,
        },
    )

    return {
        "session_id": session_id,
        "mode": payload.mode,
        "answer": result.answer,
        "citations": result.citations,
        "kg_signals": result.kg_signals,
        "provider": result.provider,
        "model": result.model,
        "timings_ms": {"retrieval": retrieval_ms, "total": total_ms},
    }


@router.post("/projects/{project_id}/query/stream")
async def studio_query_stream(
    project_id: int, payload: StudioQueryRequest, request: Request
) -> StreamingResponse:
    t0 = time.perf_counter()
    state = request.app.state
    project_instructions, history = await _load_project_and_history(
        state.db_pool, project_id, payload.session_id
    )

    effective_top_k = max(payload.top_k, 10) if payload.mode == "document" else payload.top_k
    candidate_pool = max(14, effective_top_k + 4) if payload.use_reranker else effective_top_k

    query_vec = await asyncio.to_thread(state.embedder.embed_query, payload.query)
    candidates, kg_signals = await hybrid_rrf_search(
        pool=state.db_pool,
        query_vec=query_vec,
        query_text=payload.query,
        project_id=project_id,
        selected_doc_ids=payload.selected_doc_ids,
        max_parents=candidate_pool,
    )
    ranked = (
        await asyncio.to_thread(state.reranker.rerank, payload.query, candidates, effective_top_k)
        if payload.use_reranker and candidates
        else candidates[:effective_top_k]
    )
    retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    async def event_generator():
        collected_tokens: list[str] = []
        collected_citations: list[dict[str, Any]] = []
        provider_info: dict[str, Any] = {}

        try:
            async for evt in state.synthesizer.stream_generate(
                mode=payload.mode,
                user_query=payload.query,
                contexts=ranked,
                history=history,
                project_instructions=project_instructions,
                custom_options=payload.custom_options,
                kg_signals=kg_signals,
                private_mode=payload.private_mode,
                temperature=payload.temperature,
            ):
                name = evt["event"]
                data = evt["data"]
                if name == "citations":
                    collected_citations = data
                    yield f"event: citations\ndata: {json.dumps(data)}\n\n"
                elif name == "token":
                    collected_tokens.append(data)
                    yield f"event: token\ndata: {json.dumps(data)}\n\n"
                elif name == "done":
                    provider_info = data

            full_answer = "".join(collected_tokens)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            session_id = await _persist_turn_atomically(
                pool=state.db_pool,
                project_id=project_id,
                payload=payload,
                answer=full_answer,
                citations=collected_citations,
                assistant_meta={
                    "mode": payload.mode,
                    "retrieval_ms": retrieval_ms,
                    "total_ms": total_ms,
                    **provider_info,
                },
            )
            done_payload = {
                "session_id": session_id,
                "mode": payload.mode,
                "timings_ms": {"retrieval": retrieval_ms, "total": total_ms},
                **provider_info,
            }
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/export")
async def export_studio_document(payload: ExportRequest) -> Response:
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in payload.title)[:64]

    if payload.format == "docx":
        raw = export_docx(payload.title, payload.content, payload.citations, payload.diagrams)
        media = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ext = "docx"
    elif payload.format == "pdf":
        raw = export_pdf(payload.title, payload.content, payload.citations, payload.diagrams)
        media = "application/pdf"
        ext = "pdf"
    else:
        raw = export_markdown(payload.title, payload.content, payload.citations)
        media = "text/markdown; charset=utf-8"
        ext = "md"

    return Response(
        content=raw,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.{ext}"'},
    )
