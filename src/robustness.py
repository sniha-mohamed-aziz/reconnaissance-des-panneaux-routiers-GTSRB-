"""Robustness evaluation for GTSRB models (PyTorch)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

try:
    import torch
    _inference_mode = torch.inference_mode
except Exception:  # pragma: no cover
    torch = None
    def _inference_mode():
        def _d(fn):
            return fn
        return _d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import load_config, get_paths, ensure_project_dirs, PROJECT_ROOT
from .data_loader import discover_test_records, verify_records
from .model import build_model
from .preprocessing import preprocess_for_model
from .seed import set_seed, get_device


def parse_args():
    p = argparse.ArgumentParser(description="Évaluer la robustesse du modèle")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--sample-size", type=int, default=None)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def resolve_device(arg):
    if arg in (None, "auto"):
        return get_device()
    if arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def apply_perturbation(image_rgb: np.ndarray, name: str, value):
    img = image_rgb.copy()
    if name == "original":
        return img
    if name == "brightness":
        factor = float(value)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 2] = np.clip(hsv[..., 2] * factor, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if name == "blur":
        k = int(value)
        k = k + 1 if k % 2 == 0 else k
        return cv2.GaussianBlur(img, (k, k), 0)
    if name == "noise":
        sigma = float(value)
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if name == "contrast":
        factor = float(value)
        mean = np.mean(img.astype(np.float32), axis=(0, 1), keepdims=True)
        return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255).astype(np.uint8)
    if name == "jpeg":
        quality = int(value)
        ok, enc = cv2.imencode('.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return img
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Perturbation inconnue: {name}")


@_inference_mode()
def predict_batch(model, images_rgb, model_name, device, image_size, use_clahe):
    tensors = [preprocess_for_model(img, model_name=model_name, image_size=image_size, use_clahe=use_clahe) for img in images_rgb]
    batch = torch.stack(tensors, dim=0).to(device)
    logits = model(batch)
    preds = logits.argmax(dim=1).cpu().numpy()
    return preds


def main():
    if torch is None:
        raise RuntimeError("PyTorch n'est pas installé.")

    args = parse_args()
    cfg = load_config(args.config)
    ensure_project_dirs(cfg)
    paths = get_paths(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(args.device)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else (paths["model_dir"] / "best_model.pt")
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", cfg["training"]["model"]) if isinstance(ckpt, dict) else cfg["training"]["model"]
    num_classes = int(ckpt.get("num_classes", cfg["project"]["num_classes"])) if isinstance(ckpt, dict) else int(cfg["project"]["num_classes"])
    model = build_model(model_name, num_classes=num_classes)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()

    data_dir = paths["data_dir"]
    records = verify_records(discover_test_records(data_dir), strict=True)
    sample_size = int(args.sample_size or cfg["robustness"].get("sample_size", 2000))
    sample_size = min(sample_size, len(records))
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    idx = rng.choice(len(records), size=sample_size, replace=False)
    sampled = [records[i] for i in idx]

    images = []
    labels = []
    for path, label in sampled:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        labels.append(int(label))
    labels = np.asarray(labels)

    rob_cfg = cfg.get("robustness", {})
    perturbations = [("original", [None])]
    for v in rob_cfg.get("brightness_factors", [0.7, 1.3]):
        perturbations.append(("brightness", [v]))
    for v in rob_cfg.get("blur_kernels", [3, 5]):
        perturbations.append(("blur", [v]))
    for v in rob_cfg.get("noise_sigmas", [10, 20]):
        perturbations.append(("noise", [v]))
    for v in rob_cfg.get("contrast_factors", [0.7, 1.3]):
        perturbations.append(("contrast", [v]))
    for v in rob_cfg.get("jpeg_qualities", [30, 60]):
        perturbations.append(("jpeg", [v]))

    batch_size = int(cfg.get("inference", {}).get("batch_size", 128))
    image_size = tuple(cfg["data"]["image_size"])
    use_clahe = bool(cfg["preprocessing"].get("use_clahe", True))

    rows = []
    for name, values in perturbations:
        for value in values:
            preds_all = []
            for i in range(0, len(images), batch_size):
                chunk = [apply_perturbation(im, name, value) for im in images[i:i + batch_size]]
                preds = predict_batch(model, chunk, model_name, device, image_size, use_clahe)
                preds_all.append(preds)
            preds_all = np.concatenate(preds_all)
            acc = float((preds_all == labels).mean())
            condition = name if value is None else f"{name}_{value}"
            rows.append({
                "condition": condition,
                "perturbation": name,
                "value": value,
                "accuracy": acc,
                "n_images": int(len(labels)),
            })
            print(f"[robustness] {condition}: acc={acc:.4f}")

    df = pd.DataFrame(rows)
    base_acc = float(df.loc[df["condition"] == "original", "accuracy"].iloc[0])
    df["drop_vs_original"] = base_acc - df["accuracy"]

    metrics_dir = paths["metrics_dir"]
    figures_dir = paths["figures_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = model_name
    df.to_csv(metrics_dir / f"robustness_{prefix}.csv", index=False)
    df.to_csv(metrics_dir / "robustness.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.bar(df["condition"], df["accuracy"], color="#3b82f6")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.0)
    plt.title("Robustesse du modèle aux perturbations")
    plt.tight_layout()
    plt.savefig(figures_dir / f"robustness_{prefix}.png", dpi=150)
    plt.savefig(figures_dir / "robustness.png", dpi=150)
    plt.close()

    summary = {
        "model_name": model_name,
        "checkpoint": str(ckpt_path),
        "n_images": int(len(labels)),
        "baseline_accuracy": base_acc,
        "worst_condition": df.sort_values("accuracy").iloc[0].to_dict(),
    }
    (metrics_dir / f"robustness_summary_{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
