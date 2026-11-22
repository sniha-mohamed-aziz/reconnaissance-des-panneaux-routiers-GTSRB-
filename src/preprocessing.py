import cv2
import numpy as np
from .config import IMAGE_SIZE, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE

def preprocess_rgb(image: np.ndarray, image_size=IMAGE_SIZE, use_clahe: bool = True) -> np.ndarray:
    """
    Preprocess one RGB image. Returns float32 RGB values scaled to [0, 1].
    CLAHE is applied to the L (lightness) channel in Lab color space.
    """
    if image is None or image.size == 0:
        raise ValueError("Image vide ou illisible.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        # This function expects RGB, not OpenCV's BGR.
        pass
    else:
        raise ValueError(f"Format d'image non pris en charge: {image.shape}")

    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    image = image.astype(np.uint8, copy=False)

    if use_clahe:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lightness, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        lightness = clahe.apply(lightness)
        lab = cv2.merge((lightness, a, b))
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return image.astype(np.float32) / 255.0

def preprocess_batch(images: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    return np.stack([preprocess_rgb(image, use_clahe=use_clahe) for image in images])
