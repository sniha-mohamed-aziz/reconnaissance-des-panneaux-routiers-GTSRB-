"""Image preprocessing and augmentation utilities.

The same core preprocessing is used for training, validation, test, prediction,
and live camera frames. Augmentation is applied only to training samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import cv2
import numpy as np

try:
    import torch
    from torchvision import transforms as T
except Exception:  # pragma: no cover - handled at runtime
    torch = None
    T = None

from .config import CFG, IMAGE_SIZE, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PreprocessConfig:
    image_size: Tuple[int, int] = IMAGE_SIZE
    use_clahe: bool = bool(CFG["preprocessing"]["use_clahe"])
    clahe_clip_limit: float = float(CFG["preprocessing"]["clahe_clip_limit"])
    clahe_tile_grid_size: Tuple[int, int] = tuple(CFG["preprocessing"]["clahe_tile_grid_size"])


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Image vide ou illisible.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return image.copy()
    raise ValueError(f"Format d'image non pris en charge: {image.shape}")


def apply_clahe_rgb(
    image_rgb: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def resize_rgb(image_rgb: np.ndarray, image_size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    return cv2.resize(image_rgb, tuple(image_size), interpolation=cv2.INTER_AREA)


def preprocess_rgb(
    image: np.ndarray,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    use_clahe: bool | None = None,
    clahe_clip_limit: float = CLAHE_CLIP_LIMIT,
    clahe_tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Legacy-compatible preprocessing: RGB uint8/float -> float32 [0,1], HWC."""
    image = to_rgb(image)
    image = resize_rgb(image, image_size)
    image = image.astype(np.uint8, copy=False)
    do_clahe = CFG["preprocessing"]["use_clahe"] if use_clahe is None else bool(use_clahe)
    if do_clahe:
        image = apply_clahe_rgb(image, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    return image.astype(np.float32) / 255.0


def preprocess_for_model(
    image: np.ndarray,
    model_name: str = "custom_cnn",
    image_size: Tuple[int, int] = IMAGE_SIZE,
    use_clahe: bool | None = None,
):
    """Preprocess an RGB/BGR/gray image into a model-ready torch tensor CHW."""
    if torch is None:
        raise RuntimeError("PyTorch est requis pour preprocess_for_model.")
    arr = preprocess_rgb(image, image_size=image_size, use_clahe=use_clahe)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # CHW, [0,1]
    if model_name.lower() == "resnet18":
        tensor = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(tensor)
    return tensor


def preprocess_batch(images: Iterable[np.ndarray], use_clahe: bool = True) -> np.ndarray:
    return np.stack([preprocess_rgb(image, use_clahe=use_clahe) for image in images]).astype(np.float32)


def denormalize_for_display(tensor, model_name: str = "custom_cnn") -> np.ndarray:
    """Convert CHW tensor to HWC uint8 RGB for display."""
    if torch is None:
        raise RuntimeError("PyTorch est requis.")
    x = tensor.detach().cpu().float().clone()
    if model_name.lower() == "resnet18":
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        x = x * std + mean
    x = x.clamp(0, 1).permute(1, 2, 0).numpy()
    return (x * 255).round().astype(np.uint8)


_BaseDataset = torch.utils.data.Dataset if torch is not None else object

class GTSRBDataset(_BaseDataset):
    """Dataset wrapping image paths and labels with deterministic preprocessing."""

    def __init__(self, samples, model_name: str = "custom_cnn", train: bool = False, cfg=None):
        if torch is None:
            raise RuntimeError("PyTorch est requis pour GTSRBDataset.")
        self.samples = list(samples)
        self.model_name = model_name
        self.train = train
        self.cfg = cfg or CFG
        self.image_size = tuple(self.cfg["data"]["image_size"])
        self.use_clahe = bool(self.cfg["preprocessing"]["use_clahe"])
        self.aug_cfg = self.cfg.get("augmentation", {})
        self.transform = self._build_transform()

    def _build_transform(self):
        ops = []
        if self.train and self.aug_cfg.get("enabled", True):
            rot = float(self.aug_cfg.get("rotation_degrees", 10))
            trans = tuple(self.aug_cfg.get("translate", [0.08, 0.08]))
            scale = tuple(self.aug_cfg.get("scale", [0.95, 1.05]))
            bri = float(self.aug_cfg.get("brightness", 0.2))
            con = float(self.aug_cfg.get("contrast", 0.2))
            sat = float(self.aug_cfg.get("saturation", 0.1))
            ops.append(T.RandomApply([T.RandomAffine(degrees=rot, translate=trans, scale=scale, fill=0)], p=0.7))
            ops.append(T.RandomApply([T.ColorJitter(brightness=bri, contrast=con, saturation=sat, hue=0.02)], p=0.7))
        ops.append(T.ToTensor())
        if self.model_name.lower() == "resnet18":
            ops.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
        return T.Compose(ops)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Image illisible: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = resize_rgb(image, self.image_size)
        if self.use_clahe:
            image = apply_clahe_rgb(
                image,
                clip_limit=float(self.cfg["preprocessing"]["clahe_clip_limit"]),
                tile_grid_size=tuple(self.cfg["preprocessing"]["clahe_tile_grid_size"]),
            )
        # PIL for torchvision transforms
        from PIL import Image

        pil_img = Image.fromarray(image)
        tensor = self.transform(pil_img)
        return tensor, int(label)
