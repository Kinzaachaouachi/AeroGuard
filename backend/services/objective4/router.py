from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .model_loader import ModelAssetsUnavailable, Objective4ModelLoader, get_singleton
from .pipeline import audio_analysis, fuse, image_analysis, strip_private

router = APIRouter(prefix="/api/objective4", tags=["objective4"])

MAX_VIDEO_BYTES = 250 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
DISCLAIMER = (
    "Model-generated observations for review by qualified maintenance personnel. "
    "They are not maintenance releases, inspection records, or airworthiness decisions."
)

jobs: dict[str, dict[str, Any]] = {}
_lock = threading.RLock()
_WORKERS = max(1, int(os.getenv("AERO_OBJECTIVE4_WORKERS", "1")))
_executor = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="aero-objective4")
_MAX_JOBS = max(10, int(os.getenv("AERO_OBJECTIVE4_MAX_JOBS", "100")))
_TTL = max(60, int(os.getenv("AERO_OBJECTIVE4_JOB_TTL_SECONDS", "86400")))


def get_objective4_model_loader(request: Request) -> Objective4ModelLoader:
    loader = getattr(request.app.state, "objective4_model_loader", None)
    return loader if loader is not None else get_singleton()


def _prune(now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _lock:
        done = [k for k, v in jobs.items() if v["status"] not in {"queued", "running"}]
        for k in done:
            if jobs[k]["_created_at"] < now - _TTL:
                jobs.pop(k, None)
        done = [k for k, v in jobs.items() if v["status"] not in {"queued", "running"}]
        for k in done[:-_MAX_JOBS]:
            jobs.pop(k, None)


def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    written = 0
    with dest.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail="Uploaded file exceeds the allowed size.")
            out.write(chunk)


def _set(job_id: str, **values: Any) -> None:
    with _lock:
        jobs[job_id].update(values)


def _worker(job_id: str, video_path: Path, model_loader: Objective4ModelLoader) -> None:
    _set(job_id, status="running", progress="Analyzing video frames")
    try:
        model_loader.load_models()
        image = image_analysis(video_path, model_loader)
        _set(job_id, progress="Image branch complete. Analyzing engine audio")
        audio = audio_analysis(video_path, model_loader)
        _set(job_id, progress="Audio branch complete. Fusing results")
        fusion = fuse(image, audio, model_loader)
        _set(
            job_id,
            status="completed",
            progress="Complete",
            result={
                "job_id": job_id,
                "experimental": True,
                "image": strip_private(image),
                "audio": strip_private(audio),
                "fusion": fusion,
                "disclaimer": DISCLAIMER,
            },
        )
    except Exception as exc:
        import logging

        logging.getLogger("aero.objective4").exception("Objective 4 job failed.")
        message = (
            str(exc)
            if isinstance(exc, ModelAssetsUnavailable)
            else f"Objective 4 pipeline failed: {type(exc).__name__}."
        )
        _set(job_id, status="failed", progress="Failed", error=message)
    finally:
        shutil.rmtree(video_path.parent, ignore_errors=True)


@router.post("/analyze")
async def analyze(
    video: UploadFile = File(...),
    model_loader: Objective4ModelLoader = Depends(get_objective4_model_loader),
) -> dict[str, Any]:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=415, detail="Upload a supported video format: MP4, MOV, MKV, AVI, or M4V.")

    work_dir = Path(tempfile.mkdtemp(prefix="aero_objective4_job_"))
    video_path = work_dir / f"upload{suffix}"
    try:
        _save_upload(video, video_path, MAX_VIDEO_BYTES)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    job_id = str(uuid.uuid4())
    with _lock:
        _prune()
        active = sum(v["status"] in {"queued", "running"} for v in jobs.values())
        if active >= _WORKERS:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=503, detail="Objective 4 analysis capacity is full. Retry when the active job finishes.")
        jobs[job_id] = {"status": "queued", "progress": "Queued", "result": None, "error": None, "_created_at": time.time()}
    try:
        _executor.submit(_worker, job_id, video_path, model_loader)
    except RuntimeError as exc:
        with _lock:
            jobs.pop(job_id, None)
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail="Objective 4 processing is shutting down. Retry shortly.") from exc
    return {"job_id": job_id, "status": "queued"}


@router.get("/jobs/{job_id}")
async def job_status(job_id: str) -> dict[str, Any]:
    with _lock:
        _prune()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 4 analysis job was not found or has expired.")
        return {k: v for k, v in jobs[job_id].items() if not k.startswith("_")}


@router.get("/jobs/{job_id}/report")
async def job_report(job_id: str):
    with _lock:
        _prune()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 4 analysis job was not found or has expired.")
        job = dict(jobs[job_id])
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="The Objective 4 analysis is not complete.")
    return JSONResponse(job["result"], headers={"Content-Disposition": f'attachment; filename="AERO_Objective4_{job_id}.json"'})