import cv2
import numpy as np
import torch

from backend.services.objective4.model_loader import (
    AUDIO_CLASSES,
    DEFECT_CLASSES,
    FUSION_CLASS_COUNT,
    Objective4ModelLoader,
)
from backend.services.objective4.pipeline import (
    HOP_SECONDS,
    SAMPLE_RATE,
    WINDOW_SECONDS,
    _audio_window_batches,
    _mel_tensor,
    extract_audio,
    preprocess_audio,
)


def test_research_checkpoints_load_into_their_notebook_architectures():
    loader = Objective4ModelLoader()
    models = loader.load_models()
    audio = torch.zeros((1, 1, 64, 94), device=models.device)
    image = torch.zeros((1, 3, 224, 224), device=models.device)

    with torch.inference_mode():
        assert models.engine_classifier(audio).shape == (1, len(AUDIO_CLASSES))
        assert models.audio_autoencoder(audio).shape == audio.shape
        assert models.image_classifier(image).shape == (1, len(DEFECT_CLASSES))
        assert models.late_fusion(audio, image).shape == (1, FUSION_CLASS_COUNT)


def test_audio_preprocessing_produces_the_trained_window_and_mel_shape():
    time_axis = np.arange(4 * SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    waveform = np.sin(2 * np.pi * 440 * time_axis).astype(np.float32)
    processed = preprocess_audio(waveform, SAMPLE_RATE)
    batches = list(_audio_window_batches(processed))
    windows = [window for batch in batches for window in batch]

    assert [start for start, _ in windows] == [0.0, HOP_SECONDS, 2 * HOP_SECONDS]
    assert all(segment.shape == (int(WINDOW_SECONDS * SAMPLE_RATE),) for _, segment in windows)
    mel = _mel_tensor(windows[0][1])
    assert mel.shape == (1, 64, 94)
    assert torch.isfinite(mel).all()


def test_video_without_an_audio_stream_is_reported_as_empty(tmp_path):
    video_path = tmp_path / "silent.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        2.0,
        (64, 64),
    )
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    waveform, sample_rate = extract_audio(video_path)

    assert waveform.size == 0
    assert sample_rate == SAMPLE_RATE
