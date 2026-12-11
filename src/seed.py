"""Utilities for reproducibility and runtime environment."""
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set random seeds for Python, NumPy, and PyTorch when available."""
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except Exception:
        pass

    # Legacy TensorFlow seeding for old checkpoints/scripts if present
    try:
        import tensorflow as tf  # type: ignore

        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except Exception:
        pass


def get_device(prefer_cuda: bool = True):
    """Return torch.device, falling back to CPU."""
    try:
        import torch

        if prefer_cuda and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyTorch est requis pour l'exécution du modèle.") from exc


def device_summary() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"CUDA ({name})"
        return "CPU"
    except Exception:
        return "Inconnu"
