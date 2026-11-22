
import json

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import accuracy_score

from .config import MODEL_PATH, METRIC_DIR
from .seed import set_seed
from .data_loader import load_test_dataset
from .preprocessing import preprocess_rgb


def main():
    set_seed()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle absent : {MODEL_PATH}. Lance d'abord python -m src.train"
        )

    # Chargement exclusif du test officiel.
    X, y, paths = load_test_dataset()
    model = tf.keras.models.load_model(MODEL_PATH)

    # Sous-ensemble fixe pour limiter le temps de calcul.
    limit = min(2000, len(paths))
    paths = paths[:limit]
    y_subset = y[:limit]

    raw_images = []
    for path in paths:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Image illisible : {path}")
        raw_images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    rng = np.random.default_rng(42)
    cases = []

    transforms = [
        ("original", lambda im: im),
        ("gaussian_blur_3x3", lambda im: cv2.GaussianBlur(im, (3, 3), 0)),
        ("gaussian_blur_5x5", lambda im: cv2.GaussianBlur(im, (5, 5), 0)),
    ]

    for noise_std in (10, 20):
        def add_noise(im, std=noise_std):
            noise = rng.normal(0, std, im.shape)
            return np.clip(
                im.astype(np.float32) + noise, 0, 255
            ).astype(np.uint8)

        transforms.append((f"gaussian_noise_std_{noise_std}", add_noise))

    for name, transform in transforms:
        processed = np.stack([
            preprocess_rgb(transform(image), use_clahe=True)
            for image in raw_images
        ])

        predictions = model.predict(
            processed, batch_size=128, verbose=0
        ).argmax(axis=1)

        cases.append({
            "condition": name,
            "accuracy": float(accuracy_score(y_subset, predictions)),
            "n_images": int(len(y_subset)),
        })

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(cases)
    results.to_csv(METRIC_DIR / "robustness.csv", index=False)

    print(results.to_string(index=False))
    print(f"Résultats enregistrés dans : {METRIC_DIR}")


if __name__ == "__main__":
    main()
