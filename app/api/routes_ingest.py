from __future__ import annotations

import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile

from app.ingestion.parser import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import ingest_file

router = APIRouter(prefix="/api", tags=["Ingestion"])

UPLOAD_ROOT = Path("data/uploads")


async def _run_ingest_job(
    app_state: Any,
    job_id: str,
    file_path: Path,
    project_id: int,
    domain: str | None,
) -> None:
    app_state.ingest_jobs[job_id]["status"] = "processing"
    try:
        res = await ingest_file(
            pool=app_state.db_pool,
            parser=app_state.parser,
            embedder=app_state.embedder,
            file_path=file_path,
            project_id=project_id,
            domain=domain,
        )
        app_state.ingest_jobs[job_id].update(
            {
                "status": res.status,
                "result": asdict(res),
            }
        )
    except Exception as exc:
        app_state.ingest_jobs[job_id].update({"status": "failed", "error": str(exc)})


@router.post("/projects/{project_id}/ingest", status_code=202)
async def upload_and_ingest(
    project_id: int,
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(...),
    domain: str | None = Form(default=None),
) -> dict:
    filename = Path(file.filename or "upload.pdf").name
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    async with request.app.state.db_pool.acquire() as conn:
        exists = await conn.fetchval("SELECT 1 FROM projects WHERE id = $1", project_id)
        if not exists:
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found")

    dest_dir = UPLOAD_ROOT / f"project_{project_id}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    dest_path = dest_dir / f"{job_id}_{filename}"

    content = await file.read()
    dest_path.write_bytes(content)

    request.app.state.ingest_jobs[job_id] = {
        "job_id": job_id,
        "project_id": project_id,
        "filename": filename,
        "status": "queued",
    }

    background_tasks.add_task(
        _run_ingest_job, request.app.state, job_id, dest_path, project_id, domain
    )
    return request.app.state.ingest_jobs[job_id]


@router.get("/ingest/jobs/{job_id}")
async def get_ingest_job(job_id: str, request: Request) -> dict:
    job = request.app.state.ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return job
