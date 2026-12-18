from __future__ import annotations

from pathlib import Path
import os
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, WavLMModel


ROOT = Path(__file__).resolve().parents[3]
A1_ROOT = ROOT / "assets" / "models" / "objective1" / "deployment"
AUDIO_ROOT = A1_ROOT / "audio"
VIDEO_ROOT = A1_ROOT / "video"
EYE_ROOT = A1_ROOT / "eye_tracking"

CLASSES = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
TEMPORAL_COLUMNS = [
    "gaze_0_x", "gaze_0_y", "gaze_0_z",
    "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
    "pose_Rx", "pose_Ry", "pose_Rz",
]


class A3Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(13))
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 8),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.layer_weights, dim=0)
        pooled = (embeddings * weights.view(1, 13, 1)).sum(dim=1)
        return self.classifier(pooled)


class TCNEncoderDecoder(nn.Module):
    def __init__(self, input_dim: int = 11, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.to_latent = nn.Linear(64 * 16, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 64 * 16)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(32, input_dim, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x.transpose(1, 2))
        return self.to_latent(h.flatten(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        h = self.from_latent(z).reshape(-1, 64, 16)
        reconstructed = self.decoder(h).transpose(1, 2)
        return reconstructed, z


class Objective1ModelLoader:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self._lock = Lock()
        self._wavlm = None
        self._feature_extractor = None
        self._yunet = None
        self._vgg = None
        self._audio_heads = None
        self._audio_inference_lock = Lock()
        self._video_inference_lock = Lock()

    def wavlm(self):
        with self._lock:
            if self._wavlm is None:
                self._feature_extractor = AutoFeatureExtractor.from_pretrained(
                    os.getenv("AERO_WAVLM_MODEL_PATH", "microsoft/wavlm-base-plus"),
                    local_files_only=os.getenv("AERO_WAVLM_LOCAL_ONLY", "true").casefold() not in {"0", "false", "no"},
                )
                self._wavlm = WavLMModel.from_pretrained(
                    os.getenv("AERO_WAVLM_MODEL_PATH", "microsoft/wavlm-base-plus"),
                    local_files_only=os.getenv("AERO_WAVLM_LOCAL_ONLY", "true").casefold() not in {"0", "false", "no"},
                ).to(self.device)
                self._wavlm.eval()
        return self._feature_extractor, self._wavlm

    def audio_heads(self):
        with self._lock:
            if self._audio_heads is None:
                heads = []
                for fold in range(5):
                    path = AUDIO_ROOT / "checkpoints" / f"A3_fold_{fold}.pt"
                    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                    head = A3Head()
                    head.load_state_dict(checkpoint["model_state_dict"])
                    head.eval()
                    heads.append(head)
                self._audio_heads = tuple(heads)
        return self._audio_heads

    def yunet(self):
        with self._lock:
            if self._yunet is None:
                import cv2

                path = VIDEO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
                if not path.exists():
                    raise RuntimeError(
                        "YuNet ONNX face detector is missing. The exact model was not packaged in the source artifacts."
                    )
                if path.stat().st_size < 100_000:
                    raise RuntimeError("The packaged YuNet ONNX detector is incomplete.")
                detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7, 0.3, 5000)
                self._yunet = detector
        return self._yunet

    def vgg16(self):
        with self._lock:
            if self._vgg is None:
                from torchvision.models import VGG16_Weights, vgg16

                model = vgg16(weights=None)
                model.avgpool = torch.nn.AdaptiveAvgPool2d((4, 4))
                model.classifier = nn.Sequential(
                    nn.Linear(512 * 4 * 4, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.5),
                    nn.Linear(512, 8),
                )
                model.to(self.device)
                model.eval()
                self._vgg = model
        return self._vgg
