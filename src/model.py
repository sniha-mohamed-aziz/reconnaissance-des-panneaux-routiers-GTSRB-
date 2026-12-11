"""Model definitions: custom CNN and ResNet18 transfer learning (PyTorch)."""
from __future__ import annotations

from typing import Tuple

try:
    import torch
    import torch.nn as nn
    from torchvision import models
except Exception:  # pragma: no cover
    torch = None
    nn = None
    models = None

from .config import NUM_CLASSES, IMAGE_SIZE


_BaseModule = nn.Module if nn is not None else object

class CustomCNN(_BaseModule):
    """Compact CNN for GTSRB (43 classes)."""

    def __init__(self, num_classes: int = NUM_CLASSES, in_channels: int = 3, dropout: float = 0.35):
        if nn is None:
            raise RuntimeError("PyTorch est requis pour CustomCNN.")
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Dropout(0.2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Dropout(0.25),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 4x4
            nn.Dropout(0.3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_custom_cnn(num_classes: int = NUM_CLASSES) -> "CustomCNN":
    return CustomCNN(num_classes=num_classes)


def build_resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> "nn.Module":
    if models is None:
        raise RuntimeError("torchvision est requis pour ResNet18.")
    try:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(pretrained=pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(model_name: str = "custom_cnn", num_classes: int = NUM_CLASSES, pretrained: bool = True):
    name = (model_name or "custom_cnn").lower()
    if name in {"custom_cnn", "cnn", "baseline"}:
        return build_custom_cnn(num_classes=num_classes)
    if name in {"resnet18", "resnet"}:
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Modèle inconnu: {model_name}. Utilisez 'custom_cnn' ou 'resnet18'.")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model_name: str, model) -> dict:
    return {
        "model_name": model_name,
        "num_parameters": int(count_parameters(model)),
        "image_size": list(IMAGE_SIZE),
        "num_classes": NUM_CLASSES,
    }
