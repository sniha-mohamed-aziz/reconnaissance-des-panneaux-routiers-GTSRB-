"""Training script for GTSRB (PyTorch).

Usage:
  python -m src.train --config config.yaml --model custom_cnn
  python -m src.train --config config.yaml --model resnet18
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
    import torch.nn as nn
    from torch.optim import Adam, SGD
    from torch.optim.lr_scheduler import ReduceLROnPlateau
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
from .data_loader import build_dataloaders
from .model import build_model, model_summary
from .seed import set_seed, get_device


def parse_args():
    p = argparse.ArgumentParser(description="Entraîner un modèle GTSRB")
    p.add_argument("--config", default="config.yaml", help="Chemin vers config.yaml")
    p.add_argument("--model", choices=["custom_cnn", "resnet18"], default=None, help="Modèle à entraîner")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None, help="cpu, cuda, ou auto")
    return p.parse_args()


def resolve_device(arg: str | None):
    if torch is None:
        raise RuntimeError("PyTorch n'est pas installé.")
    if arg is None or arg == "auto":
        return get_device()
    if arg == "cuda":
        if not torch.cuda.is_available():
            print("[train] CUDA demandé mais indisponible, fallback CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def build_optimizer(model, cfg):
    name = str(cfg["training"].get("optimizer", "adam")).lower()
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"].get("weight_decay", 0.0))
    if name == "sgd":
        return SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    return Adam(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer, cfg):
    name = str(cfg["training"].get("scheduler", "reduce_on_plateau")).lower()
    if name in {"none", "off", "null"}:
        return None
    return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip_norm=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        if grad_clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return running_loss / max(1, total), correct / max(1, total)


@_inference_mode()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
    return running_loss / max(1, total), correct / max(1, total)


def plot_history(history: list[dict], fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    for metric, title, fname in [("loss", "Loss", "loss.png"), ("accuracy", "Accuracy", "accuracy.png")]:
        plt.figure(figsize=(8, 5))
        plt.plot(df["epoch"], df[f"train_{metric}"], label="Train")
        plt.plot(df["epoch"], df[f"val_{metric}"], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"{title} - entraînement")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / fname, dpi=150)
        plt.close()


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, best_val_loss, cfg, history):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "model_name": cfg["training"]["model"],
            "num_classes": cfg["project"]["num_classes"],
            "config": cfg,
            "history": history,
        },
        path,
    )


def main():
    if torch is None:
        raise RuntimeError("PyTorch n'est pas installé. Installez les dépendances depuis requirements.txt.")

    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg["training"]["model"] = args.model
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.seed is not None:
        cfg["project"]["seed"] = args.seed

    ensure_project_dirs(cfg)
    paths = get_paths(cfg)
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=False)
    device = resolve_device(args.device)

    model_name = cfg["training"]["model"]
    print(f"[train] Modèle: {model_name}")
    print(f"[train] Device: {device}")
    print(f"[train] Config: {args.config}")

    train_loader, val_loader, info = build_dataloaders(cfg, model_name=model_name)
    print(f"[train] Train samples: {info['train_size']} | Val samples: {info['val_size']}")

    model = build_model(model_name=model_name, num_classes=int(cfg["project"]["num_classes"]))
    model.to(device)
    summary = model_summary(model_name, model)
    print(f"[train] Paramètres entraînables: {summary['num_parameters']:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    epochs = int(cfg["training"]["epochs"])
    patience = int(cfg["training"].get("early_stopping_patience", 5))
    grad_clip = cfg["training"].get("grad_clip_norm", 1.0)

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    history = []
    t0 = time.time()

    model_dir = paths["model_dir"]
    best_path = model_dir / "best_model.pt"
    last_path = model_dir / "last_checkpoint.pt"

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip)
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "learning_rate": lr,
            "epoch_seconds": time.time() - epoch_start,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={lr:.6g}"
        )

        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val_loss, cfg, history)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_loss, cfg, history)
            print(f"  -> Nouveau meilleur modèle sauvegardé: {best_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[train] Early stopping à l'epoch {epoch} (patience={patience}).")
                break

    total_time = time.time() - t0
    metrics_dir = paths["metrics_dir"]
    figures_dir = paths["figures_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    hist_df = pd.DataFrame(history)
    hist_path = metrics_dir / f"training_history_{model_name}.csv"
    hist_df.to_csv(hist_path, index=False)
    # also canonical name
    hist_df.to_csv(metrics_dir / "training_history.csv", index=False)

    plot_history(history, figures_dir)

    # Save class names (canonical GTSRB mapping kept from existing outputs if present)
    class_names_path = PROJECT_ROOT / "class_names.json"
    if not class_names_path.exists():
        from .predict import DEFAULT_GTSRB_NAMES
        class_names_path.write_text(
            json.dumps({str(i): n for i, n in enumerate(DEFAULT_GTSRB_NAMES)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary_out = {
        "model_name": model_name,
        "device": str(device),
        "seed": seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "total_training_seconds": float(total_time),
        "train_samples": info["train_size"],
        "val_samples": info["val_size"],
        "num_parameters": summary["num_parameters"],
        "config_used": args.config,
    }
    (metrics_dir / f"train_summary_{model_name}.json").write_text(
        json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[train] Terminé. Meilleur val_loss={best_val_loss:.4f} à l'epoch {best_epoch}.")
    print(f"[train] Modèle: {best_path}")
    print(f"[train] Historique: {hist_path}")


if __name__ == "__main__":
    main()
