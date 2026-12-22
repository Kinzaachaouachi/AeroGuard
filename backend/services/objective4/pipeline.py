from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image

from .model_loader import (
    AUDIO_ANOMALY_THRESHOLDS,
    AUDIO_CLASSES,
    DEFECT_CLASSES,
    FUSION_CLASS_COUNT,
    Objective4ModelLoader,
)

FRAME_STEP_SECONDS = 1.0
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.5
N_MELS = 64
N_FFT = 1024
MEL_HOP_LENGTH = 512
INFERENCE_BATCH_SIZE = 8
logger = logging.getLogger("aero.objective4")


def extract_audio(video_path: Path) -> tuple[np.ndarray, int]:
    import imageio_ffmpeg
    import librosa

    work = Path(tempfile.mkdtemp(prefix="aero_objective4_audio_"))
    wav = work / "audio.wav"
    try:
        try:
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-y",
                    "-i",
                    str(video_path),
                    "-map",
                    "0:a:0?",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(SAMPLE_RATE),
                    str(wav),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as exc:
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else exc.stderr or ""
            )
            if "Output file does not contain any stream" in stderr:
                return np.empty(0, dtype=np.float32), SAMPLE_RATE
            raise
        y, sr = librosa.load(str(wav), sr=SAMPLE_RATE, mono=True)
        return y.astype(np.float32), int(sr)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def preprocess_audio(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    import librosa
    import noisereduce
    from scipy.signal import butter, lfilter

    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    if waveform.size == 0:
        return waveform.astype(np.float32)

    highpass_b, highpass_a = butter(5, 20.0, btype="highpass", fs=SAMPLE_RATE)
    cleaned = lfilter(highpass_b, highpass_a, waveform)
    if np.max(np.abs(cleaned)) > 1e-6:
        cleaned = noisereduce.reduce_noise(
            y=cleaned,
            sr=SAMPLE_RATE,
            prop_decrease=0.75,
            n_fft=N_FFT,
        )
    peak = float(np.max(np.abs(cleaned)))
    if peak > 1e-6:
        cleaned = cleaned * (0.89 / peak)
    return np.asarray(cleaned, dtype=np.float32)


def _mel_tensor(segment: np.ndarray) -> torch.Tensor:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=MEL_HOP_LENGTH,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return torch.from_numpy(mel_db.astype(np.float32)).unsqueeze(0)


def _audio_windows(waveform: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    window_samples = int(WINDOW_SECONDS * SAMPLE_RATE)
    hop_samples = int(HOP_SECONDS * SAMPLE_RATE)
    for start in range(0, waveform.size, hop_samples):
        segment = waveform[start : start + window_samples]
        if segment.size == 0:
            continue
        if segment.size < window_samples:
            segment = np.pad(segment, (0, window_samples - segment.size))
        yield start / SAMPLE_RATE, np.asarray(segment, dtype=np.float32)


def _audio_window_batches(
    waveform: np.ndarray,
) -> Iterator[list[tuple[float, np.ndarray]]]:
    batch: list[tuple[float, np.ndarray]] = []
    for window in _audio_windows(waveform):
        batch.append(window)
        if len(batch) == INFERENCE_BATCH_SIZE:
            yield batch
            batch = []
    if batch:
        yield batch


def sample_frames(video_path: Path) -> Iterator[tuple[float, np.ndarray]]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Video decoding failed.")
    fps_value = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps_value) if fps_value and np.isfinite(fps_value) else 30.0
    step = max(1, int(round(fps * FRAME_STEP_SECONDS)))
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                yield frame_index / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        cap.release()


def _frame_batches(video_path: Path, transform: Any) -> Iterator[tuple[list[float], torch.Tensor]]:
    timestamps: list[float] = []
    images: list[torch.Tensor] = []
    for timestamp, frame in sample_frames(video_path):
        timestamps.append(timestamp)
        images.append(transform(Image.fromarray(frame)))
        if len(images) == INFERENCE_BATCH_SIZE:
            yield timestamps, torch.stack(images)
            timestamps, images = [], []
    if images:
        yield timestamps, torch.stack(images)


def image_analysis(video_path: Path, model_loader: Objective4ModelLoader) -> dict[str, Any]:
    try:
        models = model_loader.load_models()
        frame_predictions: list[dict[str, Any]] = []
        fusion_logits: list[np.ndarray] = []
        fusion_timestamps: list[float] = []
        for timestamps, images in _frame_batches(video_path, models.image_transform):
            image_batch = images.to(models.device)
            with model_loader.inference_lock, torch.inference_mode():
                logits = models.image_classifier(image_batch)
                fusion_batch_logits = models.late_fusion.image_model(image_batch)
                probabilities = torch.sigmoid(logits).cpu().numpy()
                fusion_logits.extend(fusion_batch_logits.cpu().numpy())
            fusion_timestamps.extend(timestamps)
            for timestamp, values in zip(timestamps, probabilities):
                detected = [
                    {"label": DEFECT_CLASSES[index], "probability": float(values[index])}
                    for index in range(len(DEFECT_CLASSES) - 1)
                    if values[index] >= 0.5
                ]
                if not detected:
                    detected = [{"label": DEFECT_CLASSES[-1], "probability": float(values[-1])}]
                frame_predictions.append({"timestamp_sec": timestamp, "predictions": detected})

        if not frame_predictions:
            return {"status": "failed", "error": "No readable video frames."}
        observed_counts = Counter(
            prediction["label"]
            for frame in frame_predictions
            for prediction in frame["predictions"]
            if prediction["label"] != DEFECT_CLASSES[-1]
        )
        observed_scores = {
            label: max(
                prediction["probability"]
                for frame in frame_predictions
                for prediction in frame["predictions"]
                if prediction["label"] == label
            )
            for label in observed_counts
        }
        return {
            "status": "available",
            "frames_analyzed": len(frame_predictions),
            "frame_interval_seconds": FRAME_STEP_SECONDS,
            "predicted_defects": [
                {
                    "label": label,
                    "frames_observed": observed_counts[label],
                    "maximum_probability": observed_scores[label],
                }
                for label in observed_counts
            ],
            "decision_threshold": 0.5,
            "timeline": frame_predictions,
            "_raw": {
                "fusion_logits": np.asarray(fusion_logits, dtype=np.float32),
                "timestamps": np.asarray(fusion_timestamps, dtype=np.float32),
            },
        }
    except Exception as exc:
        logger.exception("Objective 4 image inference failed.")
        return {"status": "failed", "error": f"Image inference failed: {type(exc).__name__}."}


def audio_analysis(video_path: Path, model_loader: Objective4ModelLoader) -> dict[str, Any]:
    try:
        waveform, sr = extract_audio(video_path)
        if waveform.size == 0:
            return {"status": "unavailable", "error": "No usable audio track was found in the video."}
        waveform = preprocess_audio(waveform, sr)
    except Exception as exc:
        logger.exception("Objective 4 audio extraction or preprocessing failed.")
        return {"status": "failed", "error": f"Audio extraction or preprocessing failed: {type(exc).__name__}."}
    if waveform.size == 0:
        return {"status": "unavailable", "error": "No usable audio samples were found in the video."}

    try:
        models = model_loader.load_models()
        segment_results: list[dict[str, Any]] = []
        segment_starts: list[float] = []
        fusion_logits: list[np.ndarray] = []
        for batch in _audio_window_batches(waveform):
            batch_starts = [start for start, _ in batch]
            segment_starts.extend(batch_starts)
            inputs = torch.stack([_mel_tensor(segment) for _, segment in batch]).to(models.device)
            with model_loader.inference_lock, torch.inference_mode():
                classifier_logits = models.engine_classifier(inputs)
                fusion_batch_logits = models.late_fusion.audio_clf(inputs)
                reconstructions = models.audio_autoencoder(inputs)
                reconstruction_errors = torch.mean(
                    (inputs - reconstructions) ** 2,
                    dim=(1, 2, 3),
                ).cpu().numpy()
                class_probabilities = torch.softmax(classifier_logits, dim=1).cpu().numpy()
                fusion_logits.extend(fusion_batch_logits.cpu().numpy())

            for (start_sec, _), probabilities, reconstruction_error in zip(
                batch,
                class_probabilities,
                reconstruction_errors,
            ):
                class_index = int(probabilities.argmax())
                engine_class = AUDIO_CLASSES[class_index]
                segment_result: dict[str, Any] = {
                    "start_sec": start_sec,
                    "end_sec": min(start_sec + WINDOW_SECONDS, waveform.size / SAMPLE_RATE),
                    "engine_type": engine_class,
                    "engine_confidence": float(probabilities[class_index]),
                }
                if engine_class == "no_engine_detected":
                    segment_result.update(
                        anomaly_detected=None,
                        reconstruction_error=None,
                        class_threshold=None,
                        anomaly_status="Not assessed because no engine was detected.",
                    )
                else:
                    threshold = AUDIO_ANOMALY_THRESHOLDS[engine_class]
                    is_anomalous = float(reconstruction_error) > threshold
                    segment_result.update(
                        anomaly_detected=is_anomalous,
                        reconstruction_error=float(reconstruction_error),
                        class_threshold=threshold,
                        anomaly_status=(
                            "Above the class-specific validation threshold."
                            if is_anomalous
                            else "At or below the class-specific validation threshold."
                        ),
                    )
                segment_results.append(segment_result)

        return {
            "status": "available",
            "segments_analyzed": len(segment_results),
            "window_seconds": WINDOW_SECONDS,
            "hop_seconds": HOP_SECONDS,
            "segments": segment_results,
            "_raw": {
                "fusion_logits": np.asarray(fusion_logits, dtype=np.float32),
                "timestamps": np.asarray(segment_starts, dtype=np.float32),
            },
        }
    except Exception as exc:
        logger.exception("Objective 4 audio inference failed.")
        return {"status": "failed", "error": f"Audio inference failed: {type(exc).__name__}."}


def fuse(
    image: dict[str, Any],
    audio: dict[str, Any],
    model_loader: Objective4ModelLoader,
) -> dict[str, Any]:
    if image.get("status") != "available" or audio.get("status") != "available":
        return {
            "status": "unavailable",
            "reason": "The image and audio branches must both return results before fusion can run.",
        }
    image_raw = image.get("_raw", {})
    audio_raw = audio.get("_raw", {})
    image_logits = np.asarray(image_raw.get("fusion_logits", []), dtype=np.float32)
    image_times = np.asarray(image_raw.get("timestamps", []), dtype=np.float32)
    audio_logits = np.asarray(audio_raw.get("fusion_logits", []), dtype=np.float32)
    audio_times = np.asarray(audio_raw.get("timestamps", []), dtype=np.float32)
    if not len(image_logits) or not len(audio_logits):
        return {"status": "unavailable", "reason": "No paired image and audio model outputs were available."}

    nearest_audio = np.abs(image_times[:, None] - audio_times[None, :]).argmin(axis=1)
    paired_audio = torch.from_numpy(audio_logits[nearest_audio]).to(model_loader.models.device)
    paired_image = torch.from_numpy(image_logits).to(model_loader.models.device)
    with model_loader.inference_lock, torch.inference_mode():
        fused_logits = model_loader.models.late_fusion.fuse_logits(paired_audio, paired_image)
    mean_logits = fused_logits.mean(dim=0).cpu().numpy()
    return {
        "status": "unvalidated",
        "paired_samples": int(len(image_logits)),
        "output_count": FUSION_CLASS_COUNT,
        "highest_scoring_output_index": int(mean_logits.argmax()),
        "mean_logits": [float(value) for value in mean_logits],
        "interpretation": (
            "Unlabelled research scores only. The notebook builds its output-label order with "
            "list(set(...)) and its shown training loop uses synthetic inputs and random targets; "
            "these scores are not maintenance findings."
        ),
    }


def strip_private(branch: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in branch.items() if not k.startswith("_")}