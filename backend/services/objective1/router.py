from __future__ import annotations

import shutil
import tempfile
import threading
import uuid
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .diagnostic_video import generate_annotated_video
from .pipeline import audio_analysis, eye_analysis, fuse, video_analysis


router = APIRouter(prefix="/api/objective1", tags=["objective1"])
MAX_VIDEO_BYTES = 250 * 1024 * 1024
MAX_TRACKING_BYTES = 20 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
TRACKING_SUFFIXES = {".csv"}
jobs: dict[str, dict[str, Any]] = {}
visualization_artifacts: dict[str, Path] = {}
_jobs_lock = threading.RLock()
_WORKER_COUNT = max(1, int(os.getenv("AERO_OBJECTIVE1_WORKERS", "1")))
_executor = ThreadPoolExecutor(max_workers=_WORKER_COUNT, thread_name_prefix="aero-objective1")
_MAX_JOBS = max(10, int(os.getenv("AERO_OBJECTIVE1_MAX_JOBS", "100")))
_JOB_TTL_SECONDS = max(60, int(os.getenv("AERO_OBJECTIVE1_JOB_TTL_SECONDS", "86400")))


def _prune_jobs(now: float | None = None) -> None:
    now = now or time.time()
    with _jobs_lock:
        expired = [key for key, value in jobs.items() if value.get("_created_at", now) < now - _JOB_TTL_SECONDS and value.get("status") not in {"queued", "running"} and value.get("visualization", {}).get("status") not in {"queued", "running"}]
        for key in expired:
            jobs.pop(key, None)
            artifact = visualization_artifacts.pop(key, None)
            if artifact:
                shutil.rmtree(artifact.parent, ignore_errors=True)
        completed = [key for key, value in jobs.items() if value.get("status") not in {"queued", "running"} and value.get("visualization", {}).get("status") not in {"queued", "running"}]
        for key in completed[:-_MAX_JOBS]:
            jobs.pop(key, None)
            artifact = visualization_artifacts.pop(key, None)
            if artifact:
                shutil.rmtree(artifact.parent, ignore_errors=True)


def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    written = 0
    with destination.open("wb") as output:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail="Uploaded file exceeds the allowed size.")
            output.write(chunk)


def _worker(job_id: str, video_path: Path, eye_path: Path | None) -> None:
    preserve_upload = False
    with _jobs_lock:
        jobs[job_id]["status"] = "running"
        jobs[job_id]["progress"] = "Running audio, video, and available behavioral branches"
    try:
        audio = audio_analysis(video_path)
        with _jobs_lock: jobs[job_id]["progress"] = "Audio branch complete"
        video = video_analysis(video_path)
        with _jobs_lock: jobs[job_id]["progress"] = "Video branch complete"
        eye = eye_analysis(eye_path)
        with _jobs_lock: jobs[job_id]["progress"] = "Eye behavioral branch complete"
        fusion = fuse(audio, video)
        with _jobs_lock: jobs[job_id].update({
            "status": "completed",
            "progress": "Complete",
            "result": {
                "job_id": job_id,
                "experimental": True,
                "audio": audio,
                "video": video,
                "eye_tracking": eye,
                "fusion": fusion,
                "disclaimer": "Experimental research estimates only. These outputs are not official accident findings, pilot diagnoses, or validated stress/fatigue/attention measurements.",
            },
        })
    except Exception as exc:
        with _jobs_lock: jobs[job_id].update({
            "status": "failed",
            "progress": "Failed",
            "error": f"Objective 1 pipeline failed: {type(exc).__name__}",
        })
        with _jobs_lock: jobs[job_id]["visualization"] = {
            "status": "failed",
            "progress": "Not started",
            "error": "Diagnostic visualization was not started because the analysis did not complete.",
        }
    else:
        try:
            _executor.submit(_visualization_worker, job_id, video_path)
            preserve_upload = True
        except Exception as exc:
            with _jobs_lock: jobs[job_id]["visualization"] = {
                "status": "failed",
                "progress": "Failed",
                "error": f"Could not start diagnostic visualization: {type(exc).__name__}: {exc}",
            }
    finally:
        if not preserve_upload:
            shutil.rmtree(video_path.parent, ignore_errors=True)


def _visualization_worker(job_id: str, video_path: Path) -> None:
    output_path = video_path.parent / "annotated_video.mp4"
    try:
        with _jobs_lock:
            visualization = jobs[job_id]["visualization"]
            visualization.update({"status": "running", "progress": "Preparing diagnostic video review", "error": None})

        def update_progress(message: str) -> None:
            with _jobs_lock: jobs[job_id]["visualization"]["progress"] = message

        details = generate_annotated_video(video_path, output_path, progress=update_progress)
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("The diagnostic video encoder returned without creating an MP4.")

        with _jobs_lock:
            visualization_artifacts[job_id] = output_path
            jobs[job_id]["visualization"] = {
            "status": "completed",
            "progress": "Complete",
            "error": None,
            "video_url": f"/api/objective1/jobs/{job_id}/visualization/video",
            **details,
        }
        for item in video_path.parent.iterdir():
            if item == output_path:
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink(missing_ok=True)
    except Exception as exc:
        with _jobs_lock:
            visualization_artifacts.pop(job_id, None)
        with _jobs_lock: jobs[job_id]["visualization"] = {
            "status": "failed",
            "progress": "Failed",
            "error": f"Diagnostic visualization failed: {type(exc).__name__}: {exc}",
        }
        shutil.rmtree(video_path.parent, ignore_errors=True)


@router.post("/analyze")
async def analyze(
    video: UploadFile = File(...),
    eye_tracking_csv: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=415, detail="Upload a supported video format: MP4, MOV, MKV, AVI, or M4V.")
    if eye_tracking_csv is not None:
        eye_suffix = Path(eye_tracking_csv.filename or "").suffix.lower()
        if eye_suffix not in TRACKING_SUFFIXES:
            raise HTTPException(status_code=415, detail="The optional tracking input must be a CSV file.")
        header = eye_tracking_csv.file.readline(64 * 1024)
        eye_tracking_csv.file.seek(0)
        try:
            columns = {item.strip().strip('"').lstrip("\ufeff") for item in header.decode("utf-8-sig").strip().split(",")}
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="The tracking CSV must be UTF-8 encoded.") from exc
        required = {"confidence", "gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_1_x", "gaze_1_y", "gaze_1_z", "gaze_angle_x", "gaze_angle_y", "pose_Rx", "pose_Ry", "pose_Rz"}
        missing = sorted(required - columns)
        if missing:
            raise HTTPException(status_code=422, detail="Tracking CSV is missing required columns: " + ", ".join(missing))

    work_dir = Path(tempfile.mkdtemp(prefix="aero_objective1_job_"))
    video_path = work_dir / f"upload{suffix}"
    try:
        _save_upload(video, video_path, MAX_VIDEO_BYTES)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    eye_path = None
    if eye_tracking_csv is not None:
        eye_path = work_dir / "openface_tracking.csv"
        try:
            _save_upload(eye_tracking_csv, eye_path, MAX_TRACKING_BYTES)
        except Exception:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _prune_jobs()
        active = sum(value.get("status") in {"queued", "running"} or value.get("visualization", {}).get("status") in {"queued", "running"} for value in jobs.values())
        if active >= _WORKER_COUNT:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=503, detail="Objective 1 analysis capacity is full. Please retry when an active job finishes.")
        jobs[job_id] = {
        "status": "queued",
        "progress": "Queued",
        "result": None,
        "error": None,
        "visualization": {
            "status": "queued",
            "progress": "Waiting for analysis to finish",
            "error": None,
        },
            "_created_at": time.time(),
        }
    try:
        _executor.submit(_worker, job_id, video_path, eye_path)
    except RuntimeError as exc:
        with _jobs_lock:
            jobs.pop(job_id, None)
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail="Objective 1 processing is shutting down. Please retry shortly.") from exc
    return {"job_id": job_id, "status": "queued"}


@router.get("/jobs/{job_id}")
async def job_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        _prune_jobs()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 1 analysis job was not found or has expired.")
        return {k: v for k, v in jobs[job_id].items() if not k.startswith("_")}


@router.get("/jobs/{job_id}/visualization")
async def visualization_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        _prune_jobs()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 1 analysis job was not found or has expired.")
        return dict(jobs[job_id]["visualization"])


@router.get("/jobs/{job_id}/visualization/video")
async def visualization_video(job_id: str):
    with _jobs_lock:
        _prune_jobs()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 1 analysis job was not found or has expired.")
        if jobs[job_id]["visualization"]["status"] != "completed":
            raise HTTPException(status_code=409, detail="The diagnostic video is not ready.")
        video_path = visualization_artifacts.get(job_id)
    if video_path is None:
        raise HTTPException(status_code=404, detail="The diagnostic video artifact is no longer available.")
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="The diagnostic video artifact is no longer available.")
    return FileResponse(str(video_path), media_type="video/mp4", headers={"Cache-Control": "no-store"})


@router.get("/jobs/{job_id}/report")
async def job_report(job_id: str):
    with _jobs_lock:
        _prune_jobs()
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Objective 1 analysis job was not found or has expired.")
        job = dict(jobs[job_id])
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="The Objective 1 analysis is not complete.")
    return JSONResponse(
        content=job["result"],
        headers={"Content-Disposition": f'attachment; filename="AERO_Objective1_{job_id}.json"'},
    )
