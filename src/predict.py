"""Prediction utilities for PyTorch GTSRB models."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _inference_mode = torch.inference_mode
except Exception:  # pragma: no cover
    torch = None
    F = None
    def _inference_mode():
        def _decorator(fn):
            return fn
        return _decorator

from .config import CFG, CLASS_NAMES_PATH, NUM_CLASSES, load_config
from .model import build_model
from .preprocessing import preprocess_for_model
from .seed import get_device

DEFAULT_GTSRB_NAMES = [
    "Limite de vitesse (20km/h)", "Limite de vitesse (30km/h)", "Limite de vitesse (50km/h)",
    "Limite de vitesse (60km/h)", "Limite de vitesse (70km/h)", "Limite de vitesse (80km/h)",
    "Fin de limite de vitesse (80km/h)", "Limite de vitesse (100km/h)", "Limite de vitesse (120km/h)",
    "Interdiction de dÃ©passer", "Interdiction de dÃ©passer pour poids lourds", "PrioritÃ© Ã  la prochaine intersection",
    "Route prioritaire", "CÃ©dez le passage", "Stop", "Circulation interdite",
    "Interdiction aux poids lourds", "Sens interdit", "Danger", "Virage dangereux Ã  gauche",
    "Virage dangereux Ã  droite", "Succession de virages", "Dos-d'Ã¢ne", "ChaussÃ©e glissante",
    "ChaussÃ©e rÃ©trÃ©cie Ã  droite", "Travaux", "Feux tricolores", "Passage piÃ©tons",
    "Passage d'enfants", "Passage de cyclistes", "Attention neige/verglas", "Passage d'animaux sauvages",
    "Fin de toutes les interdictions", "Direction obligatoire Ã  droite", "Direction obligatoire Ã  gauche",
    "Direction obligatoire tout droit", "Tout droit ou Ã  droite", "Tout droit ou Ã  gauche",
    "Contournement par la droite", "Contournement par la gauche", "Carrefour giratoire obligatoire",
    "Fin d'interdiction de dÃ©passer", "Fin d'interdiction de dÃ©passer pour poids lourds",
]


def load_class_names(cfg: dict | None = None) -> Dict[str, str]:
    cfg = cfg or load_config()
    from .config import PROJECT_ROOT

    candidates = [
        Path(cfg["paths"]["class_names_file"]),
        CLASS_NAMES_PATH,
        PROJECT_ROOT / "class_names.json",
        PROJECT_ROOT / "outputs" / "class_names.json",
        Path(cfg["paths"].get("results_dir", "results")) / "class_names.json",
        Path("outputs/class_names.json"),
    ]
    for p in candidates:
        pp = p if p.is_absolute() else (PROJECT_ROOT / p)
        if pp.exists():
            try:
                data = json.loads(pp.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                continue
    return {str(i): name for i, name in enumerate(DEFAULT_GTSRB_NAMES)}


class Predictor:
    def __init__(self, model_path: str | Path | None = None, device=None, cfg: dict | None = None):
        if torch is None:
            raise RuntimeError("PyTorch est requis pour la prÃ©diction.")
        self.cfg = cfg or load_config()
        self.device = device or get_device()
        from .config import PROJECT_ROOT

        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = Path(self.cfg["paths"]["model_dir"]) / "best_model.pt"
        if not self.model_path.is_absolute():
            self.model_path = PROJECT_ROOT / self.model_path

        self.class_names = load_class_names(self.cfg)
        self.model_name = self.cfg["training"]["model"]
        self.model = None
        self.num_classes = int(self.cfg["project"].get("num_classes", NUM_CLASSES))
        self._load()

    def _load(self):
        if not self.model_path.exists():
            legacy = self.model_path.with_suffix(".keras")
            msg = f"ModÃ¨le PyTorch introuvable: {self.model_path}. "
            if legacy.exists():
                msg += f"Un ancien modÃ¨le Keras existe ({legacy}) mais ce predictor utilise PyTorch. "
            msg += "EntraÃ®nez avec `python -m src.train`."
            raise FileNotFoundError(msg)

        ckpt = torch.load(self.model_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            self.model_name = ckpt.get("model_name", self.model_name)
            self.num_classes = int(ckpt.get("num_classes", self.num_classes))
            model = build_model(self.model_name, num_classes=self.num_classes)
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.model_name = ckpt.get("model_name", self.model_name)
            self.num_classes = int(ckpt.get("num_classes", self.num_classes))
            model = build_model(self.model_name, num_classes=self.num_classes)
            model.load_state_dict(ckpt["state_dict"])
        else:
            model = build_model(self.model_name, num_classes=self.num_classes)
            state = ckpt if isinstance(ckpt, dict) else ckpt
            model.load_state_dict(state)

        model.to(self.device)
        model.eval()
        self.model = model

    @_inference_mode()
    def predict_image(self, image_rgb: np.ndarray, top_k: int = 3) -> Dict:
        if self.model is None:
            raise RuntimeError("ModÃ¨le non chargÃ©.")
        tensor = preprocess_for_model(
            image_rgb,
            model_name=self.model_name,
            image_size=tuple(self.cfg["data"]["image_size"]),
            use_clahe=bool(self.cfg["preprocessing"].get("use_clahe", True)),
        )
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        top_k = max(1, min(int(top_k), len(probs)))
        indices = np.argsort(probs)[::-1][:top_k]
        top = [
            {
                "class_id": int(i),
                "class_name": self.class_names.get(str(int(i)), f"Classe {int(i)}"),
                "confidence": float(probs[i]),
            }
            for i in indices
        ]
        return {
            "class_id": top[0]["class_id"],
            "class_name": top[0]["class_name"],
            "confidence": top[0]["confidence"],
            "top_k": top,
            "probabilities": probs.astype(np.float32),
        }


def _center_crop_rgb(image_rgb: np.ndarray, zoom: float = 2.2) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    side = int(min(h, w) / max(1.0, float(zoom)))
    side = max(32, min(side, h, w))
    cx, cy = w // 2, h // 2
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)
    crop = image_rgb[y1:y2, x1:x2]
    return crop if crop.size else image_rgb


def _grid_scan_candidates(image_rgb: np.ndarray, *, max_boxes: int = 6) -> List[List[int]]:
    """Generate centered/multi-scale crop boxes for fallback scene scanning."""
    h, w = image_rgb.shape[:2]
    boxes: List[List[int]] = []
    for zoom in (1.6, 2.2, 3.0):
        side = int(min(h, w) / zoom)
        side = max(32, min(side, h, w))
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2); y1 = max(0, cy - side // 2)
        x2 = min(w, x1 + side); y2 = min(h, y1 + side)
        x1 = max(0, x2 - side); y1 = max(0, y2 - side)
        boxes.append([x1, y1, x2, y2])
    rows, cols = 2, 3
    crop_w = max(32, min(int(w * 0.45), w))
    crop_h = max(32, min(int(h * 0.55), h))
    for r in range(rows):
        for c in range(cols):
            cx = int((c + 0.5) * w / cols)
            cy = int((r + 0.5) * h / rows)
            x1 = max(0, cx - crop_w // 2); y1 = max(0, cy - crop_h // 2)
            x2 = min(w, x1 + crop_w); y2 = min(h, y1 + crop_h)
            x1 = max(0, x2 - crop_w); y1 = max(0, y2 - crop_h)
            boxes.append([x1, y1, x2, y2])
    uniq = []
    for b in boxes:
        if b not in uniq:
            uniq.append(b)
    return uniq[:max_boxes]


def predict_with_scene_detection(
    predictor: "Predictor",
    image_rgb: np.ndarray,
    *,
    top_k: int = 3,
    max_candidates: int = 5,
    use_grid_scan: bool = False,
) -> Dict:
    """Detect sign-like ROI in a full scene, then classify the best crop.

    Steps: detector candidates -> grid-scan fallback -> full image fallback.
    """
    from .sign_detector import detect_sign_candidates, crop_with_box

    if image_rgb is None or not hasattr(image_rgb, "shape"):
        return predictor.predict_image(image_rgb, top_k=top_k)

    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    candidates = detect_sign_candidates(bgr, max_candidates=max_candidates)

    best = None
    for cand in candidates[:max_candidates]:
        crop = crop_with_box(image_rgb, cand.as_tuple(), pad_ratio=0.10)
        res = predictor.predict_image(crop, top_k=top_k)
        score = float(res.get("confidence", 0.0))
        area_ratio = cand.area / float(max(1, h * w))
        if 0.005 <= area_ratio <= 0.6:
            score += 0.01
        item = {"score": score, "res": res, "box": [int(cand.x1), int(cand.y1), int(cand.x2), int(cand.y2)], "source": "detector"}
        if best is None or item["score"] > best["score"]:
            best = item

    scan_best = None
    if use_grid_scan:
        for box in _grid_scan_candidates(image_rgb, max_boxes=6):
            x1, y1, x2, y2 = box
            crop = image_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            res = predictor.predict_image(crop, top_k=top_k)
            score = float(res.get("confidence", 0.0))
            item = {"score": score, "res": res, "box": box, "source": "grid_scan"}
            if scan_best is None or item["score"] > scan_best["score"]:
                scan_best = item

    # stable center-crop fallback
    center = _center_crop_rgb(image_rgb, zoom=2.2)
    center_res = predictor.predict_image(center, top_k=top_k)
    ch, cw = image_rgb.shape[:2]
    side = int(min(ch, cw) / 2.2)
    ccx, ccy = cw // 2, ch // 2
    cx1 = max(0, ccx - side // 2); cy1 = max(0, ccy - side // 2)
    cx2 = min(cw, cx1 + side); cy2 = min(ch, cy1 + side)
    cx1 = max(0, cx2 - side); cy1 = max(0, cy2 - side)
    center_item = {"score": float(center_res.get("confidence", 0.0)), "res": center_res, "box": [cx1, cy1, cx2, cy2], "source": "center_crop"}

    full_res = predictor.predict_image(image_rgb, top_k=top_k)
    full_item = {"score": float(full_res.get("confidence", 0.0)) - 0.03, "res": full_res, "box": None, "source": "full_image"}

    chosen = best if best is not None else center_item
    if use_grid_scan and scan_best is not None and scan_best["score"] > chosen["score"] + 0.15:
        chosen = scan_best
    if chosen is None:
        chosen = center_item

    out = dict(chosen["res"])
    out["source"] = chosen["source"]
    out["box"] = chosen["box"]
    out["candidates"] = len(candidates)
    out.setdefault("inference_ms", float(chosen["res"].get("inference_ms", 0.0)))
    return out


def predict_image_file(image_path: str | Path, model_path: str | Path | None = None, top_k: int = 3):
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    predictor = Predictor(model_path=model_path)
    return predictor.predict_image(img, top_k=top_k)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PrÃ©dire la classe d'une image de panneau routier")
    parser.add_argument("image", help="Chemin vers l'image")
    parser.add_argument("--model", default=None, help="Chemin vers best_model.pt")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    res = predict_image_file(args.image, model_path=args.model, top_k=args.top_k)
    print(json.dumps({k: v for k, v in res.items() if k != "probabilities"}, indent=2, ensure_ascii=False))


