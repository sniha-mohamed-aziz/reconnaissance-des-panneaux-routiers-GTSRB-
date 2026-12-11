"""Lightweight traffic-sign candidate detection for live camera frames.

This does NOT replace the GTSRB classifier. It proposes sign-like ROIs so the
existing classifier can run on a crop instead of a full scene.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SignCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def _mask_from_hsv(hsv: np.ndarray) -> np.ndarray:
    # Broad ranges to survive phone camera white balance/compression.
    red1 = cv2.inRange(hsv, (0, 35, 25), (15, 255, 255))
    red2 = cv2.inRange(hsv, (155, 35, 25), (180, 255, 255))
    blue = cv2.inRange(hsv, (85, 30, 20), (140, 255, 255))
    yellow = cv2.inRange(hsv, (12, 45, 40), (45, 255, 255))
    mask = cv2.bitwise_or(red1, red2)
    mask = cv2.bitwise_or(mask, blue)
    mask = cv2.bitwise_or(mask, yellow)
    return mask


def _fill_contour_regions(mask: np.ndarray) -> np.ndarray:
    # Fill detected colored contours to turn sign borders into solid blobs.
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_or(mask, filled)


def detect_sign_candidates(
    image_bgr: np.ndarray,
    *,
    max_candidates: int = 5,
    min_area_ratio: float = 0.0008,
    max_area_ratio: float = 0.85,
) -> List[SignCandidate]:
    """Return sign-like candidate boxes (x1,y1,x2,y2) in BGR image coords."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    h, w = image_bgr.shape[:2]
    if h < 20 or w < 20:
        return []

    blur = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = _mask_from_hsv(hsv)

    # Slight edge support, but don't let edges dominate.
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    mask = cv2.bitwise_or(mask, cv2.bitwise_and(edges, edges, mask=cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)))

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = _fill_contour_regions(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    img_area = float(h * w)
    candidates: List[SignCandidate] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area <= 0:
            continue
        area_ratio = area / img_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 16 or bh < 16:
            continue
        aspect = bw / float(bh + 1e-6)
        if aspect < 0.35 or aspect > 2.8:
            continue

        peri = cv2.arcLength(cnt, True)
        circularity = 4.0 * np.pi * area / (peri * peri + 1e-6)
        rectangularity = area / float(bw * bh + 1e-6)
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / (hull_area + 1e-6)

        cx = x + bw / 2.0
        cy = y + bh / 2.0
        center_dist = np.sqrt(((cx - w / 2.0) / (w / 2.0)) ** 2 + ((cy - h / 2.0) / (h / 2.0)) ** 2)
        center_score = max(0.0, 1.0 - center_dist)

        # Favor reasonably compact, medium-sized blobs; don't over-penalize non-circles.
        score = (1.8 * min(area_ratio, 0.25)) + (0.8 * circularity) + (0.7 * rectangularity) + (0.5 * solidity) + (0.25 * center_score)
        if rectangularity < 0.2:
            score *= 0.7
        if solidity < 0.45:
            score *= 0.75

        pad = int(0.18 * max(bw, bh))
        x1, y1, x2, y2 = _clamp_box(x - pad, y - pad, x + bw + pad, y + bh + pad, w, h)
        # avoid tiny boxes after clamp
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue
        candidates.append(SignCandidate(x1=x1, y1=y1, x2=x2, y2=y2, score=float(score)))

    candidates.sort(key=lambda c: c.score, reverse=True)
    kept: List[SignCandidate] = []
    for cand in candidates:
        overlap = False
        for k in kept:
            ix1, iy1 = max(cand.x1, k.x1), max(cand.y1, k.y1)
            ix2, iy2 = min(cand.x2, k.x2), min(cand.y2, k.y2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = cand.area + k.area - inter + 1e-6
            if inter / union > 0.55:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
        if len(kept) >= max_candidates:
            break
    return kept


def crop_with_box(image: np.ndarray, box: Tuple[int, int, int, int], pad_ratio: float = 0.0) -> np.ndarray:
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    if pad_ratio > 0:
        bw, bh = x2 - x1, y2 - y1
        pad = int(pad_ratio * max(bw, bh))
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    x1, y1, x2, y2 = _clamp_box(int(x1), int(y1), int(x2), int(y2), w, h)
    crop = image[y1:y2, x1:x2]
    return crop if crop.size else image
