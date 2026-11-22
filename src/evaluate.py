
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from .config import (
    MODEL_PATH, OUTPUT_DIR, FIGURE_DIR, METRIC_DIR, NUM_CLASSES
)
from .seed import set_seed
from .data_loader import load_test_dataset


def main():
    set_seed()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle absent : {MODEL_PATH}. Lance d'abord python -m src.train"
        )

    X, y, _ = load_test_dataset()
    model = tf.keras.models.load_model(MODEL_PATH)

    probabilities = model.predict(X, batch_size=128, verbose=1)
    predictions = probabilities.argmax(axis=1)
    accuracy = accuracy_score(y, predictions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        y,
        predictions,
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        METRIC_DIR / "classification_report.csv"
    )

    matrix = confusion_matrix(
        y, predictions, labels=list(range(NUM_CLASSES))
    )
    np.savetxt(
        METRIC_DIR / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        matrix,
        cmap="Blues",
        xticklabels=range(NUM_CLASSES),
        yticklabels=range(NUM_CLASSES),
    )
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title("Matrice de confusion — test officiel GTSRB")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    # Mesure indicative du temps d'inférence.
    sample = X[:min(256, len(X))]
    _ = model.predict(sample[:1], verbose=0)

    start = time.perf_counter()
    _ = model.predict(sample, batch_size=128, verbose=0)
    elapsed = time.perf_counter() - start

    summary = {
        "evaluation_split": "official_test",
        "accuracy": float(accuracy),
        "images_evaluated": int(len(y)),
        "timed_images": int(len(sample)),
        "batch_seconds": float(elapsed),
        "mean_seconds_per_image": float(elapsed / len(sample)),
        "approx_fps": float(len(sample) / elapsed) if elapsed > 0 else None,
    }

    (METRIC_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"Rapports enregistrés dans : {METRIC_DIR}")


if __name__ == "__main__":
    main()
