from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .model_loader import CLASSES, VIDEO_ROOT


_BATCH_SIZE = 8
_FOLD_COUNT = 5
_PREPROCESS_CACHE_LIMIT_BYTES = 192 * 1024 * 1024


def _create_vgg16() -> nn.Module:
    from torchvision.models import vgg16

    model = vgg16(weights=None)
    model.avgpool = nn.AdaptiveAvgPool2d((4, 4))
    model.classifier = nn.Sequential(
        nn.Linear(512 * 4 * 4, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(512, 8),
    )
    return model


def _create_face_detector():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load the Haar face detector: {cascade_path}")
    return detector


def _predict_crops(
    crop_paths: list[Path],
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    if not crop_paths:
        return np.empty((0, len(CLASSES)), dtype=np.float32)

    checkpoint_paths = [
        VIDEO_ROOT / f"vgg16_fold{fold}_best.pth"
        for fold in range(_FOLD_COUNT)
    ]
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"VGG16 visualization checkpoints are missing: {', '.join(missing)}")

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    model = _create_vgg16()
    probability_sum = np.zeros((len(crop_paths), len(CLASSES)), dtype=np.float64)

    # The same face crops are scored by every fold. Cache their deterministic
    # resize/normalization once for short and medium clips, while keeping a
    # bounded-memory streaming path for long recordings.
    tensor_bytes = len(crop_paths) * 3 * 128 * 128 * np.dtype(np.float32).itemsize
    preprocessed = None
    if tensor_bytes <= _PREPROCESS_CACHE_LIMIT_BYTES:
        if progress:
            progress("Preparing detected faces for the five-model visual review")
        preprocessed = []
        for path in crop_paths:
            with Image.open(path) as image:
                preprocessed.append(transform(image.convert("RGB")))

    for fold, checkpoint_path in enumerate(checkpoint_paths, start=1):
        if progress:
            progress(f"Scoring detected faces with VGG16 checkpoint {fold}/{_FOLD_COUNT}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError(f"VGG16 checkpoint has no valid model_state_dict: {checkpoint_path.name}")
        model.load_state_dict(state_dict)
        model.eval()

        for start in range(0, len(crop_paths), _BATCH_SIZE):
            batch_paths = crop_paths[start:start + _BATCH_SIZE]
            if preprocessed is not None:
                images = preprocessed[start:start + len(batch_paths)]
            else:
                images = []
                for path in batch_paths:
                    with Image.open(path) as image:
                        images.append(transform(image.convert("RGB")))
            batch = torch.stack(images)
            with torch.inference_mode():
                probabilities = torch.softmax(model(batch), dim=1).cpu().numpy()
            if probabilities.shape != (len(batch_paths), len(CLASSES)) or not np.isfinite(probabilities).all():
                raise RuntimeError(f"VGG16 checkpoint {fold} returned invalid class probabilities.")
            probability_sum[start:start + len(batch_paths)] += probabilities

        del checkpoint

    return (probability_sum / _FOLD_COUNT).astype(np.float32)


def _mux_video_and_audio(
    silent_video: Path,
    source_video: Path,
    output_video: Path,
) -> bool:
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "info",
        "-y",
        "-i", str(silent_video),
        "-i", str(source_video),
        "-map", "0:v:0",
        "-map", "1:a?",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(output_video),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip()
        raise RuntimeError(
            "Could not encode the annotated MP4"
            + (f": {detail[-1200:]}" if detail else ".")
        )
    return re.search(r"Stream #1:\d+.*Audio:", completed.stderr or "") is not None


def generate_annotated_video(
    source_video: Path,
    output_video: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    silent_video = output_video.with_name(f"{output_video.stem}_silent.mp4")
    output_video.unlink(missing_ok=True)

    try:
        face_detector = _create_face_detector()
        capture = cv2.VideoCapture(str(source_video))
        if not capture.isOpened():
            raise RuntimeError("The uploaded video could not be decoded for visual review.")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("The uploaded video has invalid frame dimensions.")

        frames: list[dict[str, Any]] = []
        crop_paths: list[Path] = []
        frame_index = 0
        reported_frame_count_value = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_frame_count = (
            int(reported_frame_count_value)
            if np.isfinite(reported_frame_count_value) and reported_frame_count_value > 0
            else 0
        )

        with tempfile.TemporaryDirectory(
            prefix="aero_objective1_visual_crops_",
            dir=str(output_video.parent),
        ) as crop_dir_name:
            crop_dir = Path(crop_dir_name)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detections = face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(40, 40),
                )
                timestamp = frame_index / fps
                record: dict[str, Any] = {
                    "frame_index": frame_index,
                    "timestamp_sec": timestamp,
                    "bbox": None,
                    "crop_path": None,
                }
                if len(detections):
                    x, y, box_width, box_height = max(
                        detections,
                        key=lambda box: int(box[2]) * int(box[3]),
                    )
                    x1 = max(0, int(x))
                    y1 = max(0, int(y))
                    x2 = min(width, int(x + box_width))
                    y2 = min(height, int(y + box_height))
                    if x2 > x1 and y2 > y1:
                        crop_path = crop_dir / f"face_{frame_index:09d}.png"
                        if not cv2.imwrite(str(crop_path), frame[y1:y2, x1:x2]):
                            raise RuntimeError(f"Could not save the detected face crop at frame {frame_index}.")
                        record["bbox"] = {
                            "x": x1,
                            "y": y1,
                            "width": x2 - x1,
                            "height": y2 - y1,
                        }
                        record["crop_path"] = crop_path
                        crop_paths.append(crop_path)
                frames.append(record)
                frame_index += 1
                if progress and frame_index % 30 == 0:
                    progress(
                        f"Detecting faces in frame {frame_index}"
                        + (f" of {reported_frame_count}" if reported_frame_count > 0 else "")
                    )
            capture.release()

            if not frames:
                raise RuntimeError("The uploaded video contains no readable frames.")

            probabilities = _predict_crops(crop_paths, progress)
            prediction_by_frame: dict[int, dict[str, Any]] = {}
            for record, probability in zip(
                (frame for frame in frames if frame["crop_path"] is not None),
                probabilities,
            ):
                predicted_index = int(np.argmax(probability))
                prediction = {
                    "predicted_emotion": CLASSES[predicted_index],
                    "confidence": float(probability[predicted_index]),
                }
                record.update(prediction)
                prediction_by_frame[record["frame_index"]] = prediction

            if progress:
                progress("Writing annotated video frames")
            writer = cv2.VideoWriter(
                str(silent_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                capture.release()
                writer.release()
                raise RuntimeError("The video encoder could not create the annotated MP4.")

            rendered_frames = 0
            capture = cv2.VideoCapture(str(source_video))
            if not capture.isOpened():
                writer.release()
                raise RuntimeError("The uploaded video could not be reopened for annotation.")
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    cv2.putText(
                        frame,
                        "DIAGNOSTIC VIDEO REVIEW",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                    record = frames[rendered_frames] if rendered_frames < len(frames) else None
                    prediction = prediction_by_frame.get(rendered_frames)
                    if record is not None and record["bbox"] is not None and prediction:
                        box = record["bbox"]
                        x1, y1 = box["x"], box["y"]
                        x2, y2 = x1 + box["width"], y1 + box["height"]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{prediction['predicted_emotion']}: {prediction['confidence']:.1%}",
                            (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 255, 0),
                            2,
                        )
                    else:
                        cv2.putText(
                            frame,
                            "No face detected",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                        )
                    writer.write(frame)
                    rendered_frames += 1
                    if progress and rendered_frames % 30 == 0:
                        progress(f"Annotating frame {rendered_frames} of {len(frames)}")
            finally:
                capture.release()
                writer.release()

            if rendered_frames != len(frames):
                raise RuntimeError(
                    f"Video frame count changed during processing ({len(frames)} detected, {rendered_frames} annotated)."
                )

        if progress:
            progress("Encoding MP4 and preserving source audio")
        audio_present = _mux_video_and_audio(silent_video, source_video, output_video)
        timeline = [
            {
                "frame_index": record["frame_index"],
                "timestamp_sec": record["timestamp_sec"],
                "predicted_emotion": record["predicted_emotion"],
                "confidence": record["confidence"],
                "bbox": record["bbox"],
            }
            for record in frames
            if record.get("predicted_emotion") is not None
        ]
        return {
            "timeline": timeline,
            "fps": fps,
            "frames_processed": len(frames),
            "frames_with_face": len(timeline),
            "frames_without_face": len(frames) - len(timeline),
            "source_audio_present": audio_present,
            "audio_preserved": audio_present,
        }
    except Exception:
        output_video.unlink(missing_ok=True)
        raise
    finally:
        silent_video.unlink(missing_ok=True)
