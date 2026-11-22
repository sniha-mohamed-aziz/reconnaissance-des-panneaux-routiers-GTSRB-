from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from .config import (
    MODEL_DIR,
    OUTPUT_DIR,
    FIGURE_DIR,
    METRIC_DIR,
    MODEL_PATH,
    EPOCHS,
    BATCH_SIZE,
    RANDOM_SEED,
    NUM_CLASSES,
)
from .seed import set_seed
from .data_loader import load_train_dataset, split_train_validation
from .model import build_model


def main():
    set_seed(RANDOM_SEED)

    for folder in (MODEL_DIR, OUTPUT_DIR, FIGURE_DIR, METRIC_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("Chargement et prétraitement du dataset d'entraînement...")

    # Charger uniquement les images du dossier Train.
    X, y, paths = load_train_dataset()

    print(f"Images chargées : {len(X)}")
    print(f"Classes présentes : {len(set(y.tolist()))}")

    X_train, X_val, y_train, y_val = split_train_validation(X, y)

    print(f"Images d'entraînement : {len(X_train)}")
    print(f"Images de validation : {len(X_val)}")

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    pd.DataFrame(history.history).to_csv(
        METRIC_DIR / "training_history.csv",
        index=False,
    )

    class_names = {
        str(i): f"Classe GTSRB {i}"
        for i in range(NUM_CLASSES)
    }

    (OUTPUT_DIR / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _plot_history(history.history, FIGURE_DIR)

    print(f"Modèle sauvegardé : {MODEL_PATH}")
    print("Entraînement terminé.")
    print(f"Résultats disponibles dans : {OUTPUT_DIR}")


def _plot_history(history, out_dir: Path):
    plots = [
        ("accuracy", "Accuracy", "accuracy.png"),
        ("loss", "Loss", "loss.png"),
    ]

    for metric, title, filename in plots:
        plt.figure()
        plt.plot(history.get(metric, []), label="Entraînement")
        plt.plot(history.get("val_" + metric, []), label="Validation")
        plt.xlabel("Époque")
        plt.ylabel(title)
        plt.title(f"{title} — entraînement")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=150)
        plt.close()


if __name__ == "__main__":
    main()