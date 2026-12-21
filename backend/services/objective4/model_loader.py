from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torchvision import models, transforms


AUDIO_CLASSES = (
    "Turbofan",
    "no_engine_detected",
    "Piston",
    "Turboprop",
    "Turboshaft",
    "Unknown_Engine",
    "Diesel Engine",
)
DEFECT_CLASSES = (
    "crack",
    "dent",
    "corrosion",
    "scratch",
    "paint_damage",
    "missing_fastener",
    "no_defect",
)
AUDIO_ANOMALY_THRESHOLDS = {
    "Turbofan": 0.4032,
    "no_engine_detected": 0.3743,
    "Piston": 0.4543,
    "Turboprop": 0.3852,
    "Turboshaft": 0.3882,
    "Unknown_Engine": 0.25,
    "Diesel Engine": 0.3790,
}

_FUSION_ENGINE_CLASSES = (
    "Turbofan",
    "no_engine_detected",
    "Piston",
    "Turboprop",
    "Turboshaft",
    "Unknown_Engine",
    "Diesel Engine",
    "defecteous_engine",
)
_FUSION_STATES = ("Normal", "Anomaly")
_FUSION_IMAGE_CLASSES = (
    "crack",
    "dent",
    "corrosion",
    "scratch",
    "paint_damage",
    "missing_fastener",
    "no defects",
)
FUSION_CLASS_COUNT = len(
    set(
        [f"{engine} ({state})" for engine in _FUSION_ENGINE_CLASSES for state in _FUSION_STATES]
        + list(_FUSION_IMAGE_CLASSES)
    )
)


class TrainedAudioAutoencoder(nn.Module):
    """RegularizedConvAutoencoder from AudioModality.ipynb."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Dropout2d(0.1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=(1, 0)),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=(1, 1)),
            nn.Tanh(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.decoder(self.encoder(value))


class EngineClassifier(nn.Module):
    """RegularizedEngineClassifier from AudioModality.ipynb."""

    def __init__(self, num_classes: int = len(AUDIO_CLASSES)) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(64, num_classes))

    def forward(self, value: Tensor) -> Tensor:
        return self.fc(torch.flatten(self.conv(value), 1))


class FusionAudioAutoencoder(nn.Module):
    """AudioAutoencoder architecture embedded in LateFusion.ipynb."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2, return_indices=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, kernel_size=3, padding=1),
        )

    def forward(self, value: Tensor) -> tuple[Tensor, Tensor]:
        value = self.encoder[0](value)
        value = self.encoder[1](value)
        pooled, _ = self.encoder[2](value)
        latent = self.encoder[4](self.encoder[3](pooled))
        reconstructed = self.decoder[2](self.decoder[1](self.decoder[0](latent)))
        return reconstructed, latent


class FusionAudioClassifier(nn.Module):
    """AudioClassifier architecture embedded in LateFusion.ipynb."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Identity(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Identity(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, value: Tensor) -> Tensor:
        return self.fc(self.conv(value))


class LateFusionModel(nn.Module):
    """Final LateFusion.ipynb architecture, including its 23-output head."""

    def __init__(self, num_classes: int = FUSION_CLASS_COUNT) -> None:
        super().__init__()
        self.audio_ae = FusionAudioAutoencoder()
        self.audio_clf = FusionAudioClassifier(num_classes=10)
        self.image_model = models.resnet18(weights=None, num_classes=len(DEFECT_CLASSES))
        self.fusion_fc = nn.Sequential(
            nn.Linear(10 + len(DEFECT_CLASSES), 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def fuse_logits(self, audio_logits: Tensor, image_logits: Tensor) -> Tensor:
        return self.fusion_fc(torch.cat((audio_logits, image_logits), dim=1))

    def forward(self, audio_input: Tensor, image_input: Tensor) -> Tensor:
        return self.fuse_logits(self.audio_clf(audio_input), self.image_model(image_input))


@dataclass(frozen=True)
class Objective4Models:
    device: torch.device
    image_classifier: nn.Module
    engine_classifier: nn.Module
    audio_autoencoder: nn.Module
    late_fusion: LateFusionModel
    image_transform: Any


class ModelAssetsUnavailable(RuntimeError):
    """Raised when an Objective 4 checkpoint is missing or incompatible."""


class Objective4ModelLoader:
    def __init__(self, model_root: Path | None = None, device: str = "cpu") -> None:
        project_root = Path(__file__).resolve().parents[3]
        self.model_root = model_root or project_root / "research" / "objective4" / "experiments"
        self.device = torch.device(device)
        self.inference_lock = threading.RLock()
        self._load_lock = threading.RLock()
        self._models: Objective4Models | None = None
        self._image_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    @property
    def models(self) -> Objective4Models:
        if self._models is None:
            return self.load_models()
        return self._models

    def load_models(self) -> Objective4Models:
        if self._models is not None:
            return self._models
        with self._load_lock:
            if self._models is not None:
                return self._models

            image_model = models.resnet18(weights=None, num_classes=len(DEFECT_CLASSES))
            engine_classifier = EngineClassifier()
            audio_autoencoder = TrainedAudioAutoencoder()
            late_fusion = LateFusionModel()

            checkpoints = (
                (image_model, self.model_root / "ImageModality" / "best_image.pt"),
                (engine_classifier, self.model_root / "AudioModality" / "best_classifier.pt"),
                (audio_autoencoder, self.model_root / "AudioModality" / "best_autoencoder.pt"),
                (
                    late_fusion,
                    self.model_root / "FinalFusedModel" / "best_late_fusion_model.pt",
                ),
            )
            for model, checkpoint_path in checkpoints:
                state = self._read_state_dict(checkpoint_path)
                try:
                    model.load_state_dict(state, strict=True)
                except RuntimeError as exc:
                    raise ModelAssetsUnavailable(
                        f"Objective 4 checkpoint {checkpoint_path.name} does not match its notebook architecture."
                    ) from exc
                model.to(self.device)
                model.eval()

            self._models = Objective4Models(
                device=self.device,
                image_classifier=image_model,
                engine_classifier=engine_classifier,
                audio_autoencoder=audio_autoencoder,
                late_fusion=late_fusion,
                image_transform=self._image_transform,
            )
            return self._models

    @staticmethod
    def _read_state_dict(checkpoint_path: Path) -> dict[str, Tensor]:
        if not checkpoint_path.is_file():
            raise ModelAssetsUnavailable(
                f"Required Objective 4 checkpoint is missing: {checkpoint_path.name}."
            )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
            state = state["state_dict"]
        if not isinstance(state, dict) or not all(isinstance(value, Tensor) for value in state.values()):
            raise ModelAssetsUnavailable(
                f"Objective 4 checkpoint {checkpoint_path.name} is not a tensor state dictionary."
            )
        return state


_singleton_lock = threading.Lock()
_singleton: Objective4ModelLoader | None = None


def get_singleton() -> Objective4ModelLoader:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = Objective4ModelLoader()
    return _singleton
