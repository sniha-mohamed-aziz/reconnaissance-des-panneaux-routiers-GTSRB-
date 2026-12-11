"""Central configuration loaded from config.yaml with sensible defaults."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import copy

try:
    import yaml
except Exception:  # pragma: no cover - dependency issue surfaced at runtime
    yaml = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {"name": "Traffic Sign Recognition - GTSRB", "seed": 42, "num_classes": 43},
    "paths": {
        "data_dir": "data/raw",
        "processed_dir": "data/processed",
        "model_dir": "models",
        "results_dir": "results",
        "metrics_dir": "results/metrics",
        "figures_dir": "results/figures",
        "class_names_file": "class_names.json",
    },
    "data": {"image_size": [32, 32], "validation_size": 0.15, "num_workers": 0, "pin_memory": True},
    "preprocessing": {
        "use_clahe": True,
        "clahe_clip_limit": 2.0,
        "clahe_tile_grid_size": [8, 8],
    },
    "augmentation": {
        "enabled": True,
        "rotation_degrees": 10,
        "translate": [0.08, 0.08],
        "scale": [0.95, 1.05],
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.1,
    },
    "training": {
        "model": "custom_cnn",
        "epochs": 30,
        "batch_size": 64,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "adam",
        "scheduler": "reduce_on_plateau",
        "early_stopping_patience": 5,
        "grad_clip_norm": 1.0,
    },
    "inference": {"batch_size": 128, "top_k": 3},
    "robustness": {
        "sample_size": 2000,
        "brightness_factors": [0.7, 1.3],
        "blur_kernels": [3, 5],
        "noise_sigmas": [10, 20],
        "contrast_factors": [0.7, 1.3],
        "jpeg_qualities": [30, 60],
    },
    "camera": {"frame_skip": 3, "max_width": 640, "confidence_threshold": 0.0},
}


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    candidates = [path]
    if path.suffix.lower() == '.yaml':
        candidates.append(path.with_suffix('.json'))
    elif path.suffix.lower() == '.json':
        candidates.append(path.with_suffix('.yaml'))

    for pth in candidates:
        if not pth.exists():
            continue
        suffix = pth.suffix.lower()
        try:
            if suffix == '.json':
                import json
                data = json.loads(pth.read_text(encoding='utf-8-sig'))
            else:
                if yaml is None:
                    continue
                with pth.open('r', encoding='utf-8') as fh:
                    data = yaml.safe_load(fh) or {}
        except Exception as exc:
            raise ValueError(f"Impossible de lire {pth}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{pth} doit contenir un mapping.")
        _deep_update(cfg, data)
        break
    return cfg


def resolve_path(path_value: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (root / path)


def get_paths(cfg: Dict[str, Any] | None = None) -> Dict[str, Path]:
    cfg = cfg or load_config()
    paths = cfg["paths"]
    resolved = {k: resolve_path(v) for k, v in paths.items()}
    return resolved


CFG = load_config()
PATHS = get_paths(CFG)

# Backward-compatible constants used by legacy modules
PROJECT_ROOT_PATH = PROJECT_ROOT
DATA_DIR = PATHS["data_dir"]
MODEL_DIR = PATHS["model_dir"]
OUTPUT_DIR = PATHS["results_dir"]
FIGURE_DIR = PATHS["figures_dir"]
METRIC_DIR = PATHS["metrics_dir"]
RESULTS_DIR = PATHS["results_dir"]

IMAGE_SIZE = tuple(CFG["data"]["image_size"])
NUM_CLASSES = int(CFG["project"]["num_classes"])
VALIDATION_SIZE = float(CFG["data"]["validation_size"])
RANDOM_SEED = int(CFG["project"]["seed"])
BATCH_SIZE = int(CFG["training"]["batch_size"])
EPOCHS = int(CFG["training"]["epochs"])
LEARNING_RATE = float(CFG["training"]["learning_rate"])
CLAHE_CLIP_LIMIT = float(CFG["preprocessing"]["clahe_clip_limit"])
CLAHE_TILE_GRID_SIZE = tuple(CFG["preprocessing"]["clahe_tile_grid_size"])

MODEL_PATH = MODEL_DIR / "best_model.pt"
LEGACY_KERAS_MODEL_PATH = MODEL_DIR / "best_model.keras"
CLASS_NAMES_PATH = resolve_path(CFG["paths"]["class_names_file"])

# Compatibility aliases
OUTPUT_DIR_LEGACY = PROJECT_ROOT / "outputs"
FIGURE_DIR_LEGACY = OUTPUT_DIR_LEGACY / "figures"
METRIC_DIR_LEGACY = OUTPUT_DIR_LEGACY / "metrics"


def ensure_project_dirs(cfg: Dict[str, Any] | None = None) -> None:
    cfg = cfg or load_config()
    paths = get_paths(cfg)
    for key in ("data_dir", "processed_dir", "model_dir", "results_dir", "metrics_dir", "figures_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    (paths["results_dir"] / "README.md").parent.mkdir(parents=True, exist_ok=True)


