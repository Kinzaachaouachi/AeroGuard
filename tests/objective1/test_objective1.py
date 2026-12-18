from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import threading
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.objective1 import diagnostic_video
from backend.services.objective1 import pipeline as objective1_pipeline
import backend.services.objective1.router as objective1_router
from backend.services.objective1.model_loader import (
    A1_ROOT,
    A3Head,
    TCNEncoderDecoder,
)
from backend.services.objective1.pipeline import eye_analysis, fuse


client = TestClient(app)


def test_objective1_audio_checkpoints_match_recovered_head():
    checkpoint_dir = A1_ROOT / "audio" / "checkpoints"
    assert len(list(checkpoint_dir.glob("A3_fold_*.pt"))) == 5
    model = A3Head()
    checkpoint = torch.load(checkpoint_dir / "A3_fold_0.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    probabilities = torch.softmax(model(torch.zeros(1, 13, 768)), dim=1)
    assert probabilities.shape == (1, 8)
    assert torch.isfinite(probabilities).all()


def test_objective1_video_checkpoints_load_with_vgg_classifier():
    from backend.services.objective1.model_loader import Objective1ModelLoader

    model = Objective1ModelLoader().vgg16()
    checkpoint_dir = A1_ROOT / "video"
    assert len(list(checkpoint_dir.glob("vgg16_fold*_best.pth"))) == 5
    yunet = checkpoint_dir / "models" / "face_detection_yunet_2023mar.onnx"
    assert yunet.exists()
    checkpoint = torch.load(checkpoint_dir / "vgg16_fold0_best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(torch.zeros(1, 3, 224, 224)), dim=1)
    assert probabilities.shape == (1, 8)


def test_objective1_eye_checkpoints_and_scalers_load():
    eye_dir = A1_ROOT / "eye_tracking"
    assert len(list((eye_dir / "models").glob("eye_tcn_fold*.pth"))) == 5
    assert len(list((eye_dir / "models").glob("eye_tcn_scaler*.joblib"))) == 5
    model = TCNEncoderDecoder(input_dim=11, latent_dim=32)
    state = torch.load(eye_dir / "models" / "eye_tcn_fold0.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    embedding = model.encode(torch.zeros(1, 64, 11))
    assert embedding.shape == (1, 32)


def test_objective1_eye_branch_without_tracking_csv_is_explicit():
    result = eye_analysis(None)
    assert result["status"] == "unavailable"
    assert "OpenFace" in result["error"]
    assert result["embeddings"] is None


def test_objective1_equal_weight_fusion_is_normalized():
    audio = {
        "status": "available",
        "timeline": [{
            "start_sec": 0.0,
            "end_sec": 2.0,
            "probabilities": {
                "neutral": 0.6,
                "calm": 0.1,
                "happy": 0.1,
                "sad": 0.05,
                "angry": 0.05,
                "fearful": 0.05,
                "disgust": 0.0,
                "surprised": 0.0,
            },
        }],
    }
    video = {
        "status": "available",
        "fps": 30.0,
        "timeline": [{
            "timestamp_sec": 1.0,
            "probabilities": {
                "neutral": 0.2,
                "calm": 0.2,
                "happy": 0.2,
                "sad": 0.1,
                "angry": 0.1,
                "fearful": 0.1,
                "disgust": 0.05,
                "surprised": 0.05,
            },
        }],
    }
    result = fuse(audio, video)
    assert result is not None
    assert abs(sum(result["timeline"][0]["fused_probabilities"].values()) - 1.0) < 1e-6


def test_objective1_invalid_upload_and_job_not_found():
    response = client.post(
        "/api/objective1/analyze",
        files={"video": ("invalid.txt", b"not a video", "text/plain")},
    )
    assert response.status_code == 415
    response = client.get("/api/objective1/jobs/not-a-real-job")
    assert response.status_code == 404


def test_objective1_rejects_tracking_csv_without_required_columns():
    response = client.post(
        "/api/objective1/analyze",
        files={
            "video": ("recording.mp4", b"placeholder", "video/mp4"),
            "eye_tracking_csv": ("tracking.csv", b"frame,confidence\n0,0.95\n", "text/csv"),
        },
    )
    assert response.status_code == 422
    assert "missing required columns" in response.json()["detail"]


def test_objective1_capacity_rejection_removes_partial_upload(tmp_path, monkeypatch):
    job_id = "capacity-test-active"
    monkeypatch.setattr(objective1_router, "_WORKER_COUNT", 1)
    def create_upload_directory(**kwargs):
        path = tmp_path / "rejected-upload"
        path.mkdir()
        return str(path)

    monkeypatch.setattr(objective1_router.tempfile, "mkdtemp", create_upload_directory)
    objective1_router.jobs[job_id] = {
        "status": "running", "progress": "Running", "result": None, "error": None,
        "visualization": {"status": "queued", "progress": "Waiting", "error": None},
        "_created_at": 1e20,
    }
    try:
        response = client.post("/api/objective1/analyze", files={"video": ("record.mp4", b"video", "video/mp4")})
        assert response.status_code == 503
        assert not (tmp_path / "rejected-upload").exists()
    finally:
        objective1_router.jobs.pop(job_id, None)


def test_objective1_only_admits_one_queued_job_at_configured_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(objective1_router, "_WORKER_COUNT", 1)
    upload_dirs = []
    create_lock = threading.Lock()
    def create_upload_directory(**kwargs):
        with create_lock:
            path = tmp_path / f"queued-{len(upload_dirs)}"
            path.mkdir()
            upload_dirs.append(path)
            return str(path)

    class HoldingExecutor:
        def submit(self, target, *args):
            self.pending = (target, args)
            return None

    executor = HoldingExecutor()
    monkeypatch.setattr(objective1_router, "_executor", executor)
    monkeypatch.setattr(objective1_router.tempfile, "mkdtemp", create_upload_directory)
    def submit(index):
        return TestClient(app).post("/api/objective1/analyze", files={"video": (f"record-{index}.mp4", b"video", "video/mp4")})

    with ThreadPoolExecutor(max_workers=2) as concurrent_requests:
        responses = list(concurrent_requests.map(submit, (1, 2)))
    accepted = [response for response in responses if response.status_code == 200]
    rejected = [response for response in responses if response.status_code == 503]
    assert len(accepted) == len(rejected) == 1
    assert len(objective1_router.jobs) == 1
    assert sum(path.exists() for path in upload_dirs) == 1
    objective1_router.jobs.pop(accepted[0].json()["job_id"], None)
    for path in upload_dirs:
        objective1_router.shutil.rmtree(path, ignore_errors=True)


def test_objective1_expiry_removes_artifact_and_job(tmp_path, monkeypatch):
    job_id = "expiry-test"
    work = tmp_path / job_id
    work.mkdir()
    artifact = work / "annotated.mp4"
    artifact.write_bytes(b"artifact")
    monkeypatch.setattr(objective1_router, "_JOB_TTL_SECONDS", 60)
    objective1_router.jobs[job_id] = {
        "status": "completed", "progress": "Complete", "result": {}, "error": None,
        "visualization": {"status": "completed", "progress": "Complete", "error": None},
        "_created_at": 100,
    }
    objective1_router.visualization_artifacts[job_id] = artifact
    try:
        objective1_router._prune_jobs(now=200)
        assert job_id not in objective1_router.jobs
        assert job_id not in objective1_router.visualization_artifacts
        assert not work.exists()
    finally:
        objective1_router.jobs.pop(job_id, None)
        objective1_router.visualization_artifacts.pop(job_id, None)


def test_failed_analysis_cleans_upload_and_marks_visualization_failed(tmp_path, monkeypatch):
    job_id = "failed-analysis-cleanup"
    work = tmp_path / job_id
    work.mkdir()
    video = work / "source.mp4"
    video.write_bytes(b"not a real video")
    monkeypatch.setattr(objective1_router, "audio_analysis", lambda _path: (_ for _ in ()).throw(RuntimeError("decode failure")))
    objective1_router.jobs[job_id] = {
        "status": "queued", "progress": "Queued", "result": None, "error": None,
        "visualization": {"status": "queued", "progress": "Waiting", "error": None},
        "_created_at": 1e20,
    }
    try:
        objective1_router._worker(job_id, video, None)
        assert objective1_router.jobs[job_id]["status"] == "failed"
        assert objective1_router.jobs[job_id]["visualization"]["status"] == "failed"
        assert not work.exists()
    finally:
        objective1_router.jobs.pop(job_id, None)


def test_objective1_completed_report_is_downloadable():
    job_id = "report-download-test"
    result = {"job_id": job_id, "experimental": True}
    objective1_router.jobs[job_id] = {
        "status": "completed", "progress": "Complete", "result": result, "error": None,
        "visualization": {"status": "failed", "progress": "Failed", "error": "not available"},
        "_created_at": 1e20,
    }
    try:
        response = client.get(f"/api/objective1/jobs/{job_id}/report")
        assert response.status_code == 200
        assert response.json() == result
        assert "attachment" in response.headers["content-disposition"]
    finally:
        objective1_router.jobs.pop(job_id, None)


def test_diagnostic_video_marks_only_detected_frames_with_predictions(tmp_path, monkeypatch):
    source_path = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(
        str(source_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        2.0,
        (64, 64),
    )
    assert writer.isOpened()
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.write(np.full((64, 64, 3), 80, dtype=np.uint8))
    writer.release()

    class FakeDetector:
        def detectMultiScale(self, gray, scaleFactor, minNeighbors, minSize):
            if gray.mean() > 10:
                return np.asarray([[8, 6, 24, 30]], dtype=np.int32)
            return np.empty((0, 4), dtype=np.int32)

    class FixedVGG(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def load_state_dict(self, state_dict, strict=True):
            return None

        def forward(self, batch):
            logits = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            return logits.unsqueeze(0).repeat(batch.shape[0], 1) + self.anchor * 0

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    for fold in range(5):
        (checkpoint_dir / f"vgg16_fold{fold}_best.pth").touch()

    monkeypatch.setattr(diagnostic_video, "_create_face_detector", lambda: FakeDetector())
    monkeypatch.setattr(diagnostic_video, "_create_vgg16", FixedVGG)
    monkeypatch.setattr(diagnostic_video, "VIDEO_ROOT", checkpoint_dir)
    monkeypatch.setattr(diagnostic_video.torch, "load", lambda *args, **kwargs: {"model_state_dict": {}})

    output_path = tmp_path / "annotated.mp4"
    result = diagnostic_video.generate_annotated_video(source_path, output_path)

    assert result["frames_processed"] == 2
    assert result["frames_with_face"] == 1
    assert result["frames_without_face"] == 1
    assert result["timeline"][0]["frame_index"] == 1
    assert result["timeline"][0]["timestamp_sec"] == 0.5
    assert result["timeline"][0]["predicted_emotion"] == "neutral"
    assert 0.51 < result["timeline"][0]["confidence"] < 0.52
    assert result["timeline"][0]["bbox"] == {"x": 8, "y": 6, "width": 24, "height": 30}
    assert result["source_audio_present"] is False
    assert result["audio_preserved"] is False

    annotated = cv2.VideoCapture(str(output_path))
    assert annotated.isOpened()
    assert int(annotated.get(cv2.CAP_PROP_FRAME_COUNT)) == 2
    annotated.release()


def test_video_inference_loads_each_fold_once_for_all_sampled_frames(tmp_path, monkeypatch):
    source_path = tmp_path / "sampled-video.mp4"
    writer = cv2.VideoWriter(
        str(source_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (64, 64),
    )
    assert writer.isOpened()
    for index in range(11):
        writer.write(np.full((64, 64, 3), index * 10, dtype=np.uint8))
    writer.release()

    class FakeDetector:
        def setInputSize(self, _size):
            pass

        def detect(self, _frame):
            return 1, np.asarray([[8, 6, 24, 30, 0.99]], dtype=np.float32)

    class FixedVGG(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.loaded_folds = 0

        def load_state_dict(self, state_dict, strict=True):
            self.loaded_folds += 1

        def forward(self, batch):
            logits = torch.zeros((batch.shape[0], 8), dtype=batch.dtype, device=batch.device)
            logits[:, 0] = 2.0
            return logits + self.anchor * 0

    model = FixedVGG()
    checkpoint_dir = tmp_path / "video-checkpoints"
    checkpoint_dir.mkdir()
    for fold in range(5):
        (checkpoint_dir / f"vgg16_fold{fold}_best.pth").touch()

    loads = []

    def load_checkpoint(path, **_kwargs):
        loads.append(Path(path).name)
        return {"model_state_dict": {}}

    monkeypatch.setattr(objective1_pipeline.loader, "yunet", lambda: FakeDetector())
    monkeypatch.setattr(objective1_pipeline.loader, "vgg16", lambda: model)
    monkeypatch.setattr(objective1_pipeline.loader, "device", torch.device("cpu"))
    monkeypatch.setattr(objective1_pipeline, "VIDEO_ROOT", checkpoint_dir)
    monkeypatch.setattr(objective1_pipeline.torch, "load", load_checkpoint)

    result = objective1_pipeline.video_analysis(source_path)

    assert result["status"] == "available"
    assert result["frame_count"] == 3
    assert [row["timestamp_sec"] for row in result["timeline"]] == [0.0, 1.0, 2.0]
    assert loads == [f"vgg16_fold{fold}_best.pth" for fold in range(5)]
    assert model.loaded_folds == 5
    assert result["probabilities"]["neutral"] > 0.5


def test_visualization_routes_serve_only_completed_artifacts(tmp_path):
    job_id = "visualization-route-test"
    artifact = tmp_path / "annotated.mp4"
    artifact.write_bytes(b"test video bytes")
    objective1_router.jobs[job_id] = {
        "status": "completed",
        "visualization": {"status": "queued", "progress": "Waiting"},
    }
    objective1_router.visualization_artifacts[job_id] = artifact
    try:
        response = client.get(f"/api/objective1/jobs/{job_id}/visualization")
        assert response.status_code == 200
        assert response.json()["status"] == "queued"

        response = client.get(f"/api/objective1/jobs/{job_id}/visualization/video")
        assert response.status_code == 409

        objective1_router.jobs[job_id]["visualization"]["status"] = "completed"
        response = client.get(f"/api/objective1/jobs/{job_id}/visualization/video")
        assert response.status_code == 200
        assert response.headers["content-type"] == "video/mp4"
        assert response.content == b"test video bytes"
    finally:
        objective1_router.jobs.pop(job_id, None)
        objective1_router.visualization_artifacts.pop(job_id, None)


def test_analysis_results_complete_before_separate_visualization_runs(tmp_path, monkeypatch):
    job_id = "visualization-worker-test"
    work_dir = tmp_path / job_id
    work_dir.mkdir()
    video_path = work_dir / "upload.mp4"
    video_path.write_bytes(b"source video")
    eye_path = work_dir / "tracking.csv"
    eye_path.write_text("frame,confidence\n", encoding="utf-8")
    audio = {"status": "failed", "error": "No audio"}
    video = {"status": "failed", "error": "No detected faces"}
    eye = {"status": "unavailable"}
    fusion = None

    monkeypatch.setattr(objective1_router, "audio_analysis", lambda path: audio)
    monkeypatch.setattr(objective1_router, "video_analysis", lambda path: video)
    monkeypatch.setattr(objective1_router, "eye_analysis", lambda path: eye)
    monkeypatch.setattr(objective1_router, "fuse", lambda audio_result, video_result: fusion)

    def generate(source, output, progress=None):
        assert source.is_file()
        if progress:
            progress("Rendering frames")
        output.write_bytes(b"annotated MP4")
        return {
            "timeline": [],
            "frames_processed": 0,
            "frames_with_face": 0,
            "frames_without_face": 0,
            "source_audio_present": False,
            "audio_preserved": False,
        }

    monkeypatch.setattr(objective1_router, "generate_annotated_video", generate)

    class ImmediateExecutor:
        def submit(self, target, *args):
            target(*args)

    monkeypatch.setattr(objective1_router, "_executor", ImmediateExecutor())
    objective1_router.jobs[job_id] = {
        "status": "queued",
        "progress": "Queued",
        "result": None,
        "error": None,
        "visualization": {"status": "queued", "progress": "Waiting", "error": None},
    }
    try:
        objective1_router._worker(job_id, video_path, eye_path)
        job = objective1_router.jobs[job_id]
        assert job["status"] == "completed"
        assert job["result"]["audio"] == audio
        assert job["result"]["video"] == video
        assert job["result"]["eye_tracking"] == eye
        assert job["result"]["fusion"] is None
        assert job["visualization"]["status"] == "completed"
        assert not video_path.exists()
        assert not eye_path.exists()
        assert objective1_router.visualization_artifacts[job_id].read_bytes() == b"annotated MP4"
    finally:
        objective1_router.jobs.pop(job_id, None)
        objective1_router.visualization_artifacts.pop(job_id, None)
