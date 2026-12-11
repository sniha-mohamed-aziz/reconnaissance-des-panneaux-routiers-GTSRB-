"""GTSRB data loading utilities.

Supports official GTSRB layouts:
- Train/<class_id>/*.{png,ppm,jpg,jpeg}
- Test/*.{png,ppm,jpg,jpeg} with GT-final_test.csv

Also includes fallback discovery for common Kaggle layouts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    import torch
    from torch.utils.data import DataLoader
except Exception:  # pragma: no cover
    torch = None
    DataLoader = None

from .config import CFG, DATA_DIR, NUM_CLASSES, VALIDATION_SIZE, RANDOM_SEED, load_config
from .preprocessing import GTSRBDataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}
Sample = Tuple[Path, int]


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _read_csv_safe(csv_path: Path) -> pd.DataFrame | None:
    for sep in [";", ",", "\t"]:
        try:
            df = pd.read_csv(csv_path, sep=sep)
            if len(df.columns) > 1:
                return df
        except Exception:
            continue
    try:
        return pd.read_csv(csv_path)
    except Exception:
        return None


def _normalize_label(value) -> int | None:
    try:
        label = int(value)
    except Exception:
        return None
    if 0 <= label < NUM_CLASSES:
        return label
    return None


def _find_dir(base: Path, name: str) -> Path | None:
    direct = base / name
    if direct.is_dir():
        return direct
    lower = name.lower()
    for p in base.iterdir() if base.exists() else []:
        if p.is_dir() and p.name.lower() == lower:
            return p
    return None


def discover_train_records(data_dir: Path = DATA_DIR) -> List[Sample]:
    train_dir = _find_dir(data_dir, "Train") or _find_dir(data_dir, "Training")
    records: List[Sample] = []
    if train_dir and train_dir.is_dir():
        for class_dir in sorted(train_dir.iterdir(), key=lambda p: p.name):
            if not class_dir.is_dir():
                continue
            label = _normalize_label(class_dir.name)
            if label is None:
                continue
            for img_path in sorted(class_dir.iterdir()):
                if _is_image(img_path):
                    records.append((img_path, label))
    if records:
        return _dedupe_records(records)

    # Fallback: recursive class-folder discovery
    for p in data_dir.rglob("*") if data_dir.exists() else []:
        if p.is_dir():
            label = _normalize_label(p.name)
            if label is None:
                continue
            # avoid test dir
            if "test" in {part.lower() for part in p.parts}:
                continue
            for img_path in p.iterdir():
                if _is_image(img_path):
                    records.append((img_path, label))
    return _dedupe_records(records)


def discover_test_records(data_dir: Path = DATA_DIR) -> List[Sample]:
    test_dir = _find_dir(data_dir, "Test") or _find_dir(data_dir, "Final_Test") or _find_dir(data_dir, "Final_Test/Images")
    if not test_dir or not test_dir.is_dir():
        # fallback common Kaggle layout: data_dir/Test or subdir containing csv
        candidates = [p for p in data_dir.rglob("*") if p.is_dir() and p.name.lower() == "test"]
        test_dir = candidates[0] if candidates else None
    if not test_dir:
        return []

    csv_candidates = [
        test_dir / "GT-final_test.csv",
        test_dir / "GT-final_test.test.csv",
        data_dir / "GT-final_test.csv",
    ]
    csv_candidates.extend(test_dir.rglob("*.csv"))
    csv_path = next((p for p in csv_candidates if p.exists() and p.stat().st_size > 0), None)

    records: List[Sample] = []
    if csv_path:
        df = _read_csv_safe(csv_path)
        if df is not None:
            cols = {c.lower().strip(): c for c in df.columns}
            path_col = next((cols[k] for k in ("filename", "path", "image", "file") if k in cols), None)
            label_col = next((cols[k] for k in ("classid", "class_id", "label", "class") if k in cols), None)
            if path_col and label_col:
                for _, row in df.iterrows():
                    raw_path = str(row[path_col]).strip()
                    if not raw_path:
                        continue
                    label = _normalize_label(row[label_col])
                    if label is None:
                        continue
                    p = Path(raw_path)
                    candidates_p = [p] if p.is_absolute() else [csv_path.parent / p, test_dir / p, data_dir / p]
                    img_path = next((c for c in candidates_p if c.exists() and _is_image(c)), None)
                    if img_path is not None:
                        records.append((img_path.resolve(), label))
    if records:
        return _dedupe_records(records)

    # Fallback: images with class encoded not reliable; return empty to avoid silent leakage
    return []


def discover_records(data_dir: Path = DATA_DIR) -> List[Sample]:
    records = discover_train_records(data_dir)
    test_records = discover_test_records(data_dir)
    seen = {str(p.resolve()) for p, _ in records}
    for p, y in test_records:
        rp = str(p.resolve())
        if rp not in seen:
            records.append((p, y))
            seen.add(rp)
    if not records:
        raise FileNotFoundError(
            f"Aucune image GTSRB trouvée dans {data_dir}. Vérifiez data/README.md."
        )
    return _dedupe_records(records)


def _dedupe_records(records: Sequence[Sample]) -> List[Sample]:
    seen = {}
    for path, label in records:
        rp = str(Path(path).resolve())
        if rp not in seen:
            seen[rp] = (Path(path).resolve(), int(label))
    out = list(seen.values())
    return out


def verify_records(records: Sequence[Sample], strict: bool = False) -> List[Sample]:
    valid: List[Sample] = []
    bad = 0
    for path, label in records:
        p = Path(path)
        if not p.exists() or not _is_image(p):
            bad += 1
            continue
        if not (0 <= int(label) < NUM_CLASSES):
            bad += 1
            continue
        valid.append((p, int(label)))
    if bad:
        msg = f"{bad} échantillons ignorés (fichier manquant/corrompu/label invalide)."
        if strict and not valid:
            raise RuntimeError(msg)
        print(f"[data_loader] AVERTISSEMENT: {msg}")
    if not valid:
        raise RuntimeError("Aucun échantillon valide après vérification.")
    return valid


def class_distribution(records: Sequence[Sample]) -> dict:
    counts = {i: 0 for i in range(NUM_CLASSES)}
    for _, label in records:
        if 0 <= label < NUM_CLASSES:
            counts[label] += 1
    return counts


def split_train_validation(records: Sequence[Sample], val_size: float = VALIDATION_SIZE, seed: int = RANDOM_SEED):
    labels = [y for _, y in records]
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    can_stratify = len(set(labels)) > 1 and np.all(counts[counts > 0] >= 2)
    stratify = labels if can_stratify else None
    train_rec, val_rec = train_test_split(
        list(records), test_size=val_size, random_state=seed, shuffle=True, stratify=stratify
    )
    return list(train_rec), list(val_rec)


def build_dataloaders(cfg: dict | None = None, model_name: str | None = None):
    if torch is None or DataLoader is None:
        raise RuntimeError("PyTorch est requis pour construire les DataLoaders.")
    cfg = cfg or load_config()
    model_name = model_name or cfg["training"]["model"]
    data_dir = Path(cfg["paths"]["data_dir"]) if not Path(cfg["paths"]["data_dir"]).is_absolute() else Path(cfg["paths"]["data_dir"])
    if not data_dir.is_absolute():
        from .config import PROJECT_ROOT
        data_dir = PROJECT_ROOT / data_dir

    train_records = verify_records(discover_train_records(data_dir))
    if not train_records:
        raise RuntimeError("Aucun enregistrement d'entraînement trouvé.")

    train_rec, val_rec = split_train_validation(
        train_records,
        val_size=float(cfg["data"]["validation_size"]),
        seed=int(cfg["project"]["seed"]),
    )

    train_ds = GTSRBDataset(train_rec, model_name=model_name, train=True, cfg=cfg)
    val_ds = GTSRBDataset(val_rec, model_name=model_name, train=False, cfg=cfg)

    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"].get("num_workers", 0))
    pin_memory = bool(cfg["data"].get("pin_memory", True)) and torch.cuda.is_available()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    info = {
        "train_size": len(train_rec),
        "val_size": len(val_rec),
        "train_classes": len(set(y for _, y in train_rec)),
        "val_classes": len(set(y for _, y in val_rec)),
    }
    return train_loader, val_loader, info


def build_test_dataloader(cfg: dict | None = None, model_name: str | None = None):
    if torch is None or DataLoader is None:
        raise RuntimeError("PyTorch est requis pour construire le DataLoader de test.")
    cfg = cfg or load_config()
    model_name = model_name or cfg["training"]["model"]
    data_dir = Path(cfg["paths"]["data_dir"])
    if not data_dir.is_absolute():
        from .config import PROJECT_ROOT
        data_dir = PROJECT_ROOT / data_dir
    test_records = verify_records(discover_test_records(data_dir), strict=True)
    test_ds = GTSRBDataset(test_records, model_name=model_name, train=False, cfg=cfg)
    batch_size = int(cfg.get("inference", {}).get("batch_size", cfg["training"]["batch_size"]))
    num_workers = int(cfg["data"].get("num_workers", 0))
    pin_memory = bool(cfg["data"].get("pin_memory", True)) and torch.cuda.is_available()
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return loader, test_records


# ---------------------------------------------------------------------------
# Legacy numpy API (kept for compatibility with old scripts/notebooks)
# ---------------------------------------------------------------------------
def _load_records_as_arrays(records: Sequence[Sample], use_clahe: bool = True):
    from .preprocessing import preprocess_rgb
    import cv2

    images, labels, paths = [], [], []
    for path, label in records:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[data_loader] Image ignorée (illisible): {path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            images.append(preprocess_rgb(img, use_clahe=use_clahe))
            labels.append(int(label))
            paths.append(str(path))
        except Exception as exc:
            print(f"[data_loader] Image ignorée ({exc}): {path}")
    if not images:
        raise RuntimeError("Aucune image exploitable.")
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64), paths


def load_train_dataset(data_dir: Path = DATA_DIR, use_clahe: bool = True):
    records = verify_records(discover_train_records(Path(data_dir)))
    return _load_records_as_arrays(records, use_clahe=use_clahe)


def load_test_dataset(data_dir: Path = DATA_DIR, use_clahe: bool = True):
    records = verify_records(discover_test_records(Path(data_dir)), strict=True)
    return _load_records_as_arrays(records, use_clahe=use_clahe)


def load_dataset(data_dir: Path = DATA_DIR, use_clahe: bool = True):
    records = verify_records(discover_records(Path(data_dir)))
    return _load_records_as_arrays(records, use_clahe=use_clahe)
