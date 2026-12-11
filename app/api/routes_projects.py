from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/projects", tags=["Projects"])


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    system_instructions: str = ""


class SessionCreate(BaseModel):
    title: str = "New Session"
    mode: Literal["chat", "document", "summary", "qa_bank", "test_paper", "teach"] = "chat"
    selected_doc_ids: list[int] | None = None


class TutorProgressUpsert(BaseModel):
    session_id: int | None = None
    topic: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    mastery_level: Literal["not_started", "learning", "practicing", "mastered"] = "learning"
    increment_attempt: bool = True
    increment_hint: bool = False
    last_feedback: str = ""


@router.get("")
async def list_projects(request: Request) -> list[dict]:
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT p.*, COUNT(d.id) AS doc_count
            FROM projects p
            LEFT JOIN documents d ON d.project_id = p.id
            GROUP BY p.id
            ORDER BY p.updated_at DESC, p.id ASC
            """
        )
    return [dict(r) for r in rows]


@router.post("", status_code=201)
async def create_project(payload: ProjectCreate, request: Request) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO projects (name, description, system_instructions)
            VALUES ($1, $2, $3)
            RETURNING *
            """,
            payload.name.strip(),
            payload.description.strip(),
            payload.system_instructions.strip(),
        )
    return dict(row)


@router.delete("/{project_id}")
async def delete_project(project_id: int, request: Request) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        deleted = await conn.fetchval(
            "DELETE FROM projects WHERE id = $1 RETURNING id", project_id
        )
    if deleted is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted_project_id": int(deleted)}


@router.get("/{project_id}/documents")
async def list_project_documents(project_id: int, request: Request) -> list[dict]:
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                d.id, d.project_id, d.title, d.file_type, d.domain, d.status,
                d.metadata, d.created_at,
                (SELECT COUNT(*) FROM parent_chunks pc WHERE pc.document_id = d.id) AS parent_count,
                (SELECT COUNT(*) FROM child_chunks cc WHERE cc.document_id = d.id) AS child_count
            FROM documents d
            WHERE d.project_id = $1
            ORDER BY d.created_at DESC
            """,
            project_id,
        )
    return [dict(r) for r in rows]


@router.delete("/{project_id}/documents/{document_id}")
async def delete_document(project_id: int, document_id: int, request: Request) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        deleted = await conn.fetchval(
            "DELETE FROM documents WHERE id = $1 AND project_id = $2 RETURNING id",
            document_id,
            project_id,
        )
    if deleted is None:
        raise HTTPException(status_code=404, detail="Document not found in project")
    return {"deleted_document_id": int(deleted)}


@router.get("/{project_id}/sessions")
async def list_sessions(project_id: int, request: Request) -> list[dict]:
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT * FROM chat_sessions
            WHERE project_id = $1
            ORDER BY updated_at DESC
            """,
            project_id,
        )
    return [dict(r) for r in rows]


@router.post("/{project_id}/sessions", status_code=201)
async def create_session(project_id: int, payload: SessionCreate, request: Request) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO chat_sessions (project_id, title, mode, selected_doc_ids)
            VALUES ($1, $2, $3, $4)
            RETURNING *
            """,
            project_id,
            payload.title.strip(),
            payload.mode,
            payload.selected_doc_ids,
        )
    return dict(row)


@router.get("/{project_id}/sessions/{session_id}/messages")
async def get_session_messages(project_id: int, session_id: int, request: Request) -> list[dict]:
    async with request.app.state.db_pool.acquire() as conn:
        owner = await conn.fetchval(
            "SELECT project_id FROM chat_sessions WHERE id = $1", session_id
        )
        if owner != project_id:
            raise HTTPException(status_code=404, detail="Session not found in project")
        rows = await conn.fetch(
            """
            SELECT id, role, content, citations, metadata, created_at
            FROM chat_messages
            WHERE session_id = $1
            ORDER BY created_at ASC, id ASC
            """,
            session_id,
        )
    return [dict(r) for r in rows]


@router.get("/{project_id}/tutor-progress")
async def list_tutor_progress(project_id: int, request: Request) -> list[dict]:
    async with request.app.state.db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT * FROM tutor_progress
            WHERE project_id = $1
            ORDER BY updated_at DESC
            """,
            project_id,
        )
    return [dict(r) for r in rows]


@router.post("/{project_id}/tutor-progress")
async def upsert_tutor_progress(
    project_id: int, payload: TutorProgressUpsert, request: Request
) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO tutor_progress
                (project_id, session_id, topic, question_text, mastery_level, attempts, hints_used, last_feedback)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (project_id, topic, question_text)
            DO UPDATE SET
                mastery_level = EXCLUDED.mastery_level,
                attempts = tutor_progress.attempts + $6,
                hints_used = tutor_progress.hints_used + $7,
                last_feedback = EXCLUDED.last_feedback,
                updated_at = now()
            RETURNING *
            """,
            project_id,
            payload.session_id,
            payload.topic.strip(),
            payload.question_text.strip(),
            payload.mastery_level,
            1 if payload.increment_attempt else 0,
            1 if payload.increment_hint else 0,
            payload.last_feedback,
        )
    return dict(row)


@router.delete("/{project_id}/sessions/{session_id}")
async def delete_session(project_id: int, session_id: int, request: Request) -> dict:
    async with request.app.state.db_pool.acquire() as conn:
        deleted = await conn.fetchval(
            "DELETE FROM chat_sessions WHERE id = $1 AND project_id = $2 RETURNING id",
            session_id,
            project_id,
        )
    if deleted is None:
        raise HTTPException(status_code=404, detail="Session not found in project")
    return {"deleted_session_id": int(deleted)}
