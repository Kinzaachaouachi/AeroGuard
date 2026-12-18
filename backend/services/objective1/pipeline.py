from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .model_loader import (
    AUDIO_ROOT,
    CLASSES,
    EYE_ROOT,
    TEMPORAL_COLUMNS,
    TCNEncoderDecoder,
    VIDEO_ROOT,
    Objective1ModelLoader,
)


loader = Objective1ModelLoader()


def extract_audio(video_path: Path) -> tuple[np.ndarray, int]:
    import imageio_ffmpeg

    work_dir = tempfile.mkdtemp(prefix="aero_objective1_audio_")
    audio_path = Path(work_dir) / "audio.wav"
    try:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(audio_path),
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        waveform, sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
        return waveform.astype(np.float32), int(sample_rate)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def audio_analysis(video_path: Path) -> dict[str, Any]:
    try:
        waveform, sample_rate = extract_audio(video_path)
    except Exception as exc:
        return {"status": "failed", "error": f"Audio extraction failed: {type(exc).__name__}", "timeline": [], "probabilities": None}
    if len(waveform) < 16000:
        return {"status": "failed", "error": "The video contains fewer than one second of usable audio.", "timeline": [], "probabilities": None}
    try:
        extractor, backbone = loader.wavlm()
        segment_length = 2.0
        step = 0.5
        duration = len(waveform) / sample_rate
        segment_times: list[tuple[float, float]] = []
        ensemble_probabilities: list[np.ndarray] = []

        heads = loader.audio_heads()
        for start in np.arange(0, max(duration - segment_length, 0) + step, step):
            end = min(start + segment_length, duration)
            segment = waveform[int(start * sample_rate):int(end * sample_rate)]
            if len(segment) < sample_rate:
                segment = np.pad(segment, (0, sample_rate - len(segment)))
            encoded = extractor(segment, sampling_rate=16000, return_tensors="pt", padding=True)
            input_values = encoded["input_values"].to(loader.device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(loader.device)
            with loader._audio_inference_lock, torch.inference_mode():
                outputs = backbone(input_values=input_values, attention_mask=attention_mask, output_hidden_states=True)
                hidden = torch.stack(
                    [state.mean(dim=1) for state in list(outputs.hidden_states)[:13]],
                    dim=1,
                )

            fold_probs = []
            with loader._audio_inference_lock, torch.inference_mode():
                for head in heads:
                    logits = head(hidden)
                    fold_probs.append(torch.softmax(logits, dim=1)[0].cpu().numpy())
            ensemble_probabilities.append(np.mean(fold_probs, axis=0))
            segment_times.append((float(start), float(end)))

        probabilities = np.asarray(ensemble_probabilities, dtype=np.float32)
        timeline = [
            {
                "start_sec": start,
                "end_sec": end,
                "predicted_emotion": CLASSES[int(np.argmax(prob))],
                "probabilities": {name: float(prob[i]) for i, name in enumerate(CLASSES)},
            }
            for (start, end), prob in zip(segment_times, probabilities)
        ]
        aggregated = probabilities.mean(axis=0)
        aggregated = aggregated / aggregated.sum()
        return {
            "status": "available",
            "timeline": timeline,
            "probabilities": {name: float(aggregated[i]) for i, name in enumerate(CLASSES)},
            "segment_count": len(timeline),
        }
    except Exception as exc:
        return {"status": "failed", "error": f"Audio inference failed: {type(exc).__name__}: {exc}", "timeline": [], "probabilities": None}


def _padding_crop(frame: np.ndarray, box: list[float]) -> np.ndarray:
    import cv2

    x, y, bw, bh = map(int, box)
    side = int(np.ceil(max(bw, bh) * 1.35))
    cx = x + bw / 2
    cy = y + bh / 2
    x1 = int(round(cx - side / 2))
    y1 = int(round(cy - side / 2))
    x2 = x1 + side
    y2 = y1 + side
    h, w = frame.shape[:2]
    crop = cv2.copyMakeBorder(
        frame,
        max(0, -y1),
        max(0, y2 - h),
        max(0, -x1),
        max(0, x2 - w),
        cv2.BORDER_REPLICATE,
    )
    return crop[max(0, y1):max(0, y1) + side, max(0, x1):max(0, x1) + side]


def video_analysis(video_path: Path) -> dict[str, Any]:
    import cv2

    try:
        detector = loader.yunet()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"status": "failed", "error": "Video decoding failed.", "timeline": [], "probabilities": None}
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps):
            fps = 30.0
        face_crops: list[Path] = []
        frame_times: list[float] = []
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        try:
            with tempfile.TemporaryDirectory(prefix="aero_objective1_faces_") as crop_directory:
                frame_index = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_index % 5 == 0:
                        h, w = frame.shape[:2]
                        with loader._video_inference_lock:
                            detector.setInputSize((w, h))
                            _, faces = detector.detect(frame)
                        if faces is not None and len(faces):
                            areas = faces[:, 2] * faces[:, 3]
                            best = faces[int(np.argmax(areas))]
                            crop = _padding_crop(frame, best[:4].astype(float).tolist())
                            crop224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
                            rgb = cv2.cvtColor(crop224, cv2.COLOR_BGR2RGB)
                            crop_path = Path(crop_directory) / f"face_{len(face_crops):09d}.png"
                            if not cv2.imwrite(str(crop_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                                raise RuntimeError("Could not save a sampled face crop for video inference.")
                            face_crops.append(crop_path)
                            frame_times.append(frame_index / fps)
                    frame_index += 1
                cap.release()

                if not face_crops:
                    return {"status": "failed", "error": "No faces were detected by the YuNet checkpoint.", "timeline": [], "probabilities": None}

                model = loader.vgg16()
                probability_sum = np.zeros((len(face_crops), len(CLASSES)), dtype=np.float64)
                batch_size = 8
                with loader._video_inference_lock:
                    for fold in range(5):
                        checkpoint = torch.load(
                            VIDEO_ROOT / f"vgg16_fold{fold}_best.pth",
                            map_location="cpu",
                            weights_only=False,
                        )
                        model.load_state_dict(checkpoint["model_state_dict"])
                        model.eval()
                        del checkpoint
                        for start in range(0, len(face_crops), batch_size):
                            images = []
                            for crop_path in face_crops[start:start + batch_size]:
                                with Image.open(crop_path) as image:
                                    images.append(transform(image.convert("RGB")))
                            batch = torch.stack(images).to(loader.device)
                            with torch.inference_mode():
                                probs = torch.softmax(model(batch), dim=1).cpu().numpy()
                            probability_sum[start:start + len(images)] += probs
                probabilities = (probability_sum / 5).astype(np.float32)
        finally:
            cap.release()

        if not face_crops:
            return {"status": "failed", "error": "No faces were detected by the YuNet checkpoint.", "timeline": [], "probabilities": None}
        timeline = [
            {
                "timestamp_sec": float(time),
                "predicted_emotion": CLASSES[int(np.argmax(prob))],
                "probabilities": {name: float(prob[i]) for i, name in enumerate(CLASSES)},
            }
            for time, prob in zip(frame_times, probabilities)
        ]
        aggregated = probabilities.mean(axis=0)
        aggregated = aggregated / aggregated.sum()
        return {
            "status": "available",
            "timeline": timeline,
            "probabilities": {name: float(aggregated[i]) for i, name in enumerate(CLASSES)},
            "frame_count": len(timeline),
            "fps": float(fps),
        }
    except Exception as exc:
        return {"status": "failed", "error": f"Video inference failed: {type(exc).__name__}: {exc}", "timeline": [], "probabilities": None}


def eye_analysis(eye_csv: Path | None) -> dict[str, Any]:
    if eye_csv is None:
        return {
            "status": "unavailable",
            "error": "Live OpenFace extraction is not available in this environment. Supply an OpenFace-compatible tracking CSV to run the TCN behavioral representation.",
            "timeline": [],
            "embeddings": None,
        }
    try:
        df = pd.read_csv(eye_csv)
        missing = [column for column in TEMPORAL_COLUMNS + ["confidence"] if column not in df.columns]
        if missing:
            return {"status": "failed", "error": f"OpenFace-compatible CSV is missing columns: {', '.join(missing)}", "timeline": [], "embeddings": None}
        df = df[df["confidence"].astype(float) >= 0.8].copy()
        values = df[TEMPORAL_COLUMNS].apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both").to_numpy(dtype=np.float32)
        if len(values) < 2 or not np.isfinite(values).all():
            return {"status": "failed", "error": "Insufficient valid tracking frames after confidence filtering.", "timeline": [], "embeddings": None}
        positions = np.linspace(0, len(values) - 1, 64)
        left = np.floor(positions).astype(int)
        right = np.ceil(positions).astype(int)
        alpha = (positions - left)[:, None]
        raw_sequence = (values[left] * (1 - alpha) + values[right] * alpha).astype(np.float32)
        embeddings: dict[str, list[float]] = {}
        measurements = []
        for fold in range(5):
            scaler_data = joblib.load(EYE_ROOT / "models" / f"eye_tcn_scaler_fold{fold}.joblib")
            scaler = scaler_data["scaler"]
            scaled = scaler.transform(raw_sequence).astype(np.float32)
            model = TCNEncoderDecoder(input_dim=11, latent_dim=32)
            state = torch.load(EYE_ROOT / "models" / f"eye_tcn_fold{fold}.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            with torch.inference_mode():
                embedding = model.encode(torch.from_numpy(scaled).unsqueeze(0))[0].cpu().numpy()
            embeddings[f"fold_{fold}"] = embedding.astype(float).tolist()

        if "gaze_angle_x" in df.columns:
            source = df[TEMPORAL_COLUMNS + ["confidence"]].iloc[np.linspace(0, len(df) - 1, min(232, len(df))).astype(int)]
            measurements = [
                {"time_sec": float(index / 30.09469451290699), **row.to_dict()}
                for index, (_, row) in enumerate(source.iterrows())
            ]
        return {
            "status": "available",
            "timeline": measurements,
            "embeddings": embeddings,
            "interpretation": "32-dimensional behavioral representations; not emotion, stress, fatigue, attention, workload, or fitness predictions.",
        }
    except Exception as exc:
        return {"status": "failed", "error": f"Eye behavioral inference failed: {type(exc).__name__}: {exc}", "timeline": [], "embeddings": None}


def fuse(audio: dict[str, Any], video: dict[str, Any]) -> dict[str, Any] | None:
    if audio.get("status") != "available" or video.get("status") != "available":
        return None
    fps = video.get("fps", 30.0)
    frame_times = np.asarray([item["timestamp_sec"] for item in video["timeline"]], dtype=np.float64)
    rows = []
    for window in audio["timeline"]:
        start = window["start_sec"]
        end = window["end_sec"]
        mask = (frame_times >= start) & (frame_times < end + 1e-8)
        video_probabilities = np.asarray([
            [item["probabilities"][name] for name in CLASSES]
            for item in video["timeline"]
        ])
        if not mask.any():
            continue
        video_average = video_probabilities[mask].mean(axis=0)
        audio_average = np.asarray([window["probabilities"][name] for name in CLASSES])
        fused = (audio_average + video_average) / 2
        fused = fused / fused.sum()
        ai = int(np.argmax(audio_average))
        vi = int(np.argmax(video_average))
        fi = int(np.argmax(fused))
        rows.append({
            "start_sec": start,
            "end_sec": end,
            "audio_emotion": CLASSES[ai],
            "video_emotion": CLASSES[vi],
            "fused_emotion": CLASSES[fi],
            "branches_agree": ai == vi,
            "audio_probabilities": {name: float(audio_average[i]) for i, name in enumerate(CLASSES)},
            "video_probabilities": {name: float(video_average[i]) for i, name in enumerate(CLASSES)},
            "fused_probabilities": {name: float(fused[i]) for i, name in enumerate(CLASSES)},
        })
    if not rows:
        return None
    return {
        "status": "available",
        "method": "Equal-weight 50/50 late probability averaging",
        "timeline": rows,
        "limitations": "Experimental and not calibrated or validated as a pilot diagnosis.",
    }
