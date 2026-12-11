"""Evaluation script for GTSRB models (PyTorch).

Computes accuracy, macro precision/recall/F1, classification report,
confusion matrix, per-class accuracy, top-k accuracy, and inference timing.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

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
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import load_config, get_paths, ensure_project_dirs, PROJECT_ROOT
from .data_loader import build_test_dataloader
from .model import build_model
from .predict import load_class_names
from .seed import set_seed, get_device


def parse_args():
    p = argparse.ArgumentParser(description="Évaluer un modèle GTSRB")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--model", choices=["custom_cnn", "resnet18"], default=None)
    p.add_argument("--checkpoint", default=None, help="Chemin vers .pt")
    p.add_argument("--split", choices=["test"], default="test")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def resolve_device(arg: str | None):
    if arg in (None, "auto"):
        return get_device()
    if arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@_inference_mode()
def run_inference(model, loader, device):
    model.eval()
    all_probs = []
    all_targets = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.numpy())
    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return probs, targets


def measure_inference(model, loader, device, warmup=5, batches=20):
    model.eval()
    # collect a batch
    batch = None
    for inputs, _ in loader:
        batch = inputs.to(device)
        break
    if batch is None:
        return None
    with torch.inference_mode():
        for _ in range(min(warmup, 3)):
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        n = min(batches, 30)
        t0 = time.perf_counter()
        for _ in range(n):
            _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    total_images = n * batch.size(0)
    return {
        "timed_images": int(total_images),
        "batch_size": int(batch.size(0)),
        "batches_timed": int(n),
        "total_seconds": float(elapsed),
        "mean_seconds_per_image": float(elapsed / total_images),
        "approx_fps": float(total_images / elapsed) if elapsed > 0 else None,
    }


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path, normalize: bool = False):
    matrix = cm.astype(np.float64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0)
    plt.figure(figsize=(18, 15))
    sns.heatmap(matrix, cmap="Blues", xticklabels=range(len(labels)), yticklabels=range(len(labels)),
                square=False, cbar=True, fmt=".2f" if normalize else "d")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title("Matrice de confusion" + (" normalisée" if normalize else ""))
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    if torch is None:
        raise RuntimeError("PyTorch n'est pas installé.")

    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg["training"]["model"] = args.model
    ensure_project_dirs(cfg)
    paths = get_paths(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(args.device)

    model_name = cfg["training"]["model"]
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (paths["model_dir"] / "best_model.pt")
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_model_name = ckpt.get("model_name", model_name) if isinstance(ckpt, dict) else model_name
    num_classes = int(ckpt.get("num_classes", cfg["project"]["num_classes"])) if isinstance(ckpt, dict) else int(cfg["project"]["num_classes"])

    model = build_model(ckpt_model_name, num_classes=num_classes)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)

    test_loader, test_records = build_test_dataloader(cfg, model_name=ckpt_model_name)
    probs, y_true = run_inference(model, test_loader, device)
    y_pred = probs.argmax(axis=1)

    class_names_map = load_class_names(cfg)
    labels = list(range(num_classes))
    target_names = [class_names_map.get(str(i), f"Classe {i}") for i in labels]

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    top3 = float(np.mean([1.0 if yt in np.argsort(p)[::-1][:3] else 0.0 for p, yt in zip(probs, y_true)]))
    top5 = float(np.mean([1.0 if yt in np.argsort(p)[::-1][:5] else 0.0 for p, yt in zip(probs, y_true)]))

    report_dict = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    metrics_dir = paths["metrics_dir"]
    figures_dir = paths["figures_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{ckpt_model_name}"
    report_df.to_csv(metrics_dir / f"classification_report_{prefix}.csv")
    report_df.to_csv(metrics_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.savetxt(metrics_dir / f"confusion_matrix_{prefix}.csv", cm, delimiter=",", fmt="%d")
    np.savetxt(metrics_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    plot_confusion_matrix(cm, target_names, figures_dir / f"confusion_matrix_{prefix}.png", normalize=False)
    plot_confusion_matrix(cm, target_names, figures_dir / "confusion_matrix.png", normalize=False)
    plot_confusion_matrix(cm, target_names, figures_dir / f"confusion_matrix_normalized_{prefix}.png", normalize=True)

    per_class_acc = []
    for i in labels:
        mask = y_true == i
        total = int(mask.sum())
        correct = int((y_pred[mask] == i).sum()) if total else 0
        per_class_acc.append({
            "class_id": i,
            "class_name": target_names[i],
            "accuracy": float(correct / total) if total else 0.0,
            "support": total,
        })
    per_class_df = pd.DataFrame(per_class_acc).sort_values("accuracy")
    per_class_df.to_csv(metrics_dir / f"per_class_accuracy_{prefix}.csv", index=False)

    timing = measure_inference(model, test_loader, device)

    # hardest classes
    hardest = per_class_df.head(10)[["class_id", "class_name", "accuracy", "support"]].to_dict(orient="records")

    summary = {
        "model_name": ckpt_model_name,
        "checkpoint": str(ckpt_path),
        "split": "official_test",
        "device": str(device),
        "num_classes": num_classes,
        "images_evaluated": int(len(y_true)),
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "top3_accuracy": top3,
        "top5_accuracy": top5,
        "hardest_classes": hardest,
        "timing": timing,
    }

    (metrics_dir / f"summary_{prefix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (metrics_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "hardest_classes"}, indent=2, ensure_ascii=False))
    print(f"[evaluate] Rapport: {metrics_dir / f'classification_report_{prefix}.csv'}")
    print(f"[evaluate] Matrice: {figures_dir / f'confusion_matrix_{prefix}.png'}")


if __name__ == "__main__":
    main()
