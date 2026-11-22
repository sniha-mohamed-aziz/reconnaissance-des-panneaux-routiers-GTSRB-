"""GTSRB loader supporting common Kaggle folder layouts and the official CSV layout."""
from pathlib import Path
import csv
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA_DIR, NUM_CLASSES, VALIDATION_SIZE, RANDOM_SEED
from .preprocessing import preprocess_rgb

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}

def _read_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def _class_from_path(path: Path):
    # Typical layout: Train/0/..., train/00000/..., or train/00000_*.png
    for part in reversed(path.parts[:-1]):
        if part.isdigit():
            value = int(part)
            if 0 <= value < NUM_CLASSES:
                return value
    stem = path.stem
    first = stem.split("_")[0]
    if first.isdigit() and 0 <= int(first) < NUM_CLASSES:
        return int(first)
    return None

def _find_class_folders(root: Path):
    candidates = []
    for p in root.rglob("*"):
        if p.is_dir() and p.name.isdigit() and 0 <= int(p.name) < NUM_CLASSES:
            imgs = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS]
            if imgs:
                candidates.append((p, imgs))
    # Prefer the deepest/common class directory collection and deduplicate images.
    images = {}
    for _, paths in candidates:
        for path in paths:
            images[str(path.resolve())] = path
    return list(images.values())

def _load_from_class_folders(root: Path):
    paths = _find_class_folders(root)
    records = []
    for path in paths:
        label = _class_from_path(path)
        if label is not None:
            records.append((path, label))
    return records

def _load_from_csv(root: Path):
    records = []
    for csv_path in root.rglob("*.csv"):
        try:
            frame = pd.read_csv(csv_path)
        except Exception:
            continue
        lower = {c.lower(): c for c in frame.columns}
        label_col = next((lower[k] for k in ("classid", "class_id", "label") if k in lower), None)
        path_col = next((lower[k] for k in ("path", "filename", "file", "image") if k in lower), None)
        if label_col is None or path_col is None:
            continue
        for _, row in frame.iterrows():
            p = Path(str(row[path_col]))
            candidates = [p] if p.is_absolute() else [csv_path.parent / p, root / p]
            image_path = next((x for x in candidates if x.exists()), None)
            try:
                label = int(row[label_col])
            except (ValueError, TypeError):
                continue
            if image_path and 0 <= label < NUM_CLASSES and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append((image_path, label))
    # Remove duplicate path-label pairs.
    unique = {}
    for path, label in records:
        unique[(str(path.resolve()), label)] = (path, label)
    return list(unique.values())

def discover_records(data_dir: Path = DATA_DIR):
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset introuvable: {data_dir}\n"
            "Téléchargez GTSRB et placez les données extraites dans data/raw/."
        )
    records = _load_from_csv(data_dir)
    if not records:
        records = _load_from_class_folders(data_dir)
    if not records:
        raise RuntimeError(
            "Aucune image GTSRB avec étiquette n'a été trouvée. "
            "Vérifiez l'arborescence sous data/raw/ et consultez README.md."
        )
    # Prefer a single unique image path; preserve first label.
    unique = {}
    for path, label in records:
        unique[str(path.resolve())] = (path, label)
    records = list(unique.values())
    labels = {label for _, label in records}
    if len(labels) < NUM_CLASSES:
        print(f"AVERTISSEMENT: {len(labels)} classes trouvées sur {NUM_CLASSES}.")
    return records

def load_dataset(data_dir: Path = DATA_DIR, use_clahe: bool = True):
    records = discover_records(data_dir)
    images, labels, kept_paths = [], [], []
    for path, label in records:
        raw = _read_image(path)
        if raw is None:
            print(f"Image ignorée (illisible): {path}")
            continue
        try:
            images.append(preprocess_rgb(raw, use_clahe=use_clahe))
            labels.append(label)
            kept_paths.append(str(path))
        except Exception as exc:
            print(f"Image ignorée ({exc}): {path}")
    if not images:
        raise RuntimeError("Aucune image exploitable.")
    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, kept_paths

def split_train_validation(X, y):
    counts = np.bincount(y, minlength=NUM_CLASSES)
    stratify = y if np.all(counts[counts > 0] >= 2) and len(np.unique(y)) > 1 else None
    return train_test_split(
        X, y, test_size=VALIDATION_SIZE, random_state=RANDOM_SEED,
        stratify=stratify, shuffle=True
    )

def _records_to_arrays(records, use_clahe=True):
    images, labels, kept_paths = [], [], []

    for path, label in records:
        raw = _read_image(path)
        if raw is None:
            print(f"Image illisible, ignorée : {path}")
            continue

        try:
            images.append(preprocess_rgb(raw, use_clahe=use_clahe))
            labels.append(label)
            kept_paths.append(str(path))
        except Exception as exc:
            print(f"Image ignorée ({exc}) : {path}")

    if not images:
        raise RuntimeError("Aucune image exploitable.")

    return (
        np.asarray(images, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        kept_paths,
    )


def load_train_dataset(data_dir=DATA_DIR, use_clahe=True):
    """Charge uniquement les images du dossier Train."""
    train_dir = next(
        (p for p in (data_dir / "Train", data_dir / "train") if p.is_dir()),
        None,
    )
    if train_dir is None:
        raise FileNotFoundError(f"Dossier Train introuvable dans {data_dir}")

    records = _load_from_class_folders(train_dir)
    if not records:
        raise RuntimeError(f"Aucune image classée trouvée dans {train_dir}")

    print(f"Images d'entraînement détectées : {len(records)}")
    return _records_to_arrays(records, use_clahe)


def load_test_dataset(data_dir=DATA_DIR, use_clahe=True):
    """Charge uniquement le test officiel et ses annotations."""
    test_dir = next(
        (p for p in (data_dir / "Test", data_dir / "test") if p.is_dir()),
        None,
    )
    if test_dir is None:
        raise FileNotFoundError(f"Dossier Test introuvable dans {data_dir}")

    csv_path = test_dir / "GT-final_test.csv"
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"CSV d'annotations absent ou vide : {csv_path}"
        )

    frame = pd.read_csv(csv_path, sep=";")

    required = {"Filename", "ClassId"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Colonnes attendues : {required}. Colonnes trouvées : "
            f"{list(frame.columns)}"
        )

    records = []
    for _, row in frame.iterrows():
        path = test_dir / str(row["Filename"])
        label = int(row["ClassId"])

        if not 0 <= label < NUM_CLASSES:
            raise ValueError(f"Classe invalide {label} dans {csv_path}")
        if not path.is_file():
            raise FileNotFoundError(f"Image référencée introuvable : {path}")

        records.append((path, label))

    if len(records) != len(set(str(p.resolve()) for p, _ in records)):
        raise ValueError("Le CSV contient des noms d'images dupliqués.")

    print(f"Images du test officiel : {len(records)}")
    return _records_to_arrays(records, use_clahe)
