"""Streamlit camera/video processing utilities."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np

try:
    import av
    from streamlit_webrtc import VideoProcessorBase
except Exception:  # pragma: no cover
    av = None
    VideoProcessorBase = object


class SignVideoProcessor(VideoProcessorBase):
    """Processes frames from browser/WebRTC camera and overlays predictions."""

    def __init__(self, predictor=None, frame_skip: int = 3, top_k: int = 3, max_width: int = 640, zoom: float = 1.0, smooth_window: int = 7):
        self.predictor = predictor
        self.frame_skip = max(1, int(frame_skip))
        self.top_k = max(1, int(top_k))
        self.max_width = int(max_width)
        self.zoom = max(1.0, float(zoom))
        self.frame_count = 0
        self.lock = threading.Lock()
        self.last_result = None
        self.last_error = None
        self.last_infer_ms = 0.0
        self.last_box = None  # (x1,y1,x2,y2) in processed-frame coords
        self._history = deque(maxlen=max(3, int(smooth_window)))
        self._stable_class_id = None
        self._stable_hits = 0

    def update_predictor(self, predictor):
        with self.lock:
            self.predictor = predictor
            self.last_result = None
            self.last_error = None

    def set_zoom(self, zoom: float):
        with self.lock:
            self.zoom = max(1.0, float(zoom))

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        # Resize for performance (display frame)
        h, w = img.shape[:2]
        if self.max_width and w > self.max_width:
            scale = self.max_width / float(w)
            img_proc = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            img_proc = img

        ph, pw = img_proc.shape[:2]
        with self.lock:
            zoom = float(self.zoom)

        # Fallback center ROI (used when detector finds nothing)
        side = int(min(ph, pw) / max(1.0, zoom))
        side = max(32, min(side, ph, pw))
        cx, cy = pw // 2, ph // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(pw, x1 + side)
        y2 = min(ph, y1 + side)
        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)
        center_roi = img_proc[y1:y2, x1:x2]

        do_infer = (self.frame_count % self.frame_skip == 0) or (self.last_result is None)
        if do_infer:
            predictor = None
            with self.lock:
                predictor = self.predictor
            if predictor is not None:
                try:
                    rgb_full = cv2.cvtColor(img_proc, cv2.COLOR_BGR2RGB)
                    t0 = time.perf_counter()
                    # Fast live path: 1 detector candidate, else 1 center crop (max 1-2 inferences).
                    from src.sign_detector import detect_sign_candidates, crop_with_box
                    candidates = detect_sign_candidates(img_proc, max_candidates=1)
                    chosen_res = None
                    chosen_box = None
                    best_score = -1.0
                    if candidates:
                        cand = candidates[0]
                        crop = crop_with_box(rgb_full, cand.as_tuple(), pad_ratio=0.10)
                        res = predictor.predict_image(crop, top_k=self.top_k)
                        best_score = float(res.get("confidence", 0.0))
                        chosen_res = dict(res)
                        chosen_res["source"] = "detector"
                        chosen_res["candidates"] = len(candidates)
                        chosen_box = cand.as_tuple()

                    # Fallback to center crop only when no decent detector result.
                    if chosen_res is None or best_score < 0.55:
                        center_res = predictor.predict_image(cv2.cvtColor(center_roi, cv2.COLOR_BGR2RGB), top_k=self.top_k)
                        center_score = float(center_res.get("confidence", 0.0))
                        if chosen_res is None or center_score >= best_score:
                            chosen_res = dict(center_res)
                            chosen_res["source"] = "center_crop"
                            chosen_res["candidates"] = len(candidates)
                            chosen_box = (x1, y1, x2, y2)
                    infer_ms = (time.perf_counter() - t0) * 1000
                    chosen_res["box"] = list(chosen_box) if chosen_box else None
                    chosen_res.setdefault("inference_ms", infer_ms)
                    with self.lock:
                        # Temporal smoothing: stabilise live predictions (reduces flicker/confusion).
                        self._history.append({
                            "class_id": int(chosen_res.get("class_id", -1)),
                            "confidence": float(chosen_res.get("confidence", 0.0)),
                            "result": dict(chosen_res),
                        })
                        stable = dict(chosen_res)
                        if self._history:
                            # Vote by (count, confidence sum) to reduce single-frame mistakes.
                            scores = {}
                            counts = {}
                            for item in self._history:
                                cid = item["class_id"]
                                scores[cid] = scores.get(cid, 0.0) + float(item["confidence"])
                                counts[cid] = counts.get(cid, 0) + 1
                            best_cid = max(scores.keys(), key=lambda c: (counts.get(c, 0), scores.get(c, 0.0)))

                            # Hysteresis: avoid switching on weak/ambiguous frames.
                            cur_cid = int(chosen_res.get("class_id", -1))
                            cur_conf = float(chosen_res.get("confidence", 0.0))
                            if self._stable_class_id is None:
                                self._stable_class_id = best_cid
                                self._stable_hits = counts.get(best_cid, 1)
                            elif best_cid == self._stable_class_id:
                                self._stable_hits = counts.get(best_cid, self._stable_hits)
                            else:
                                # Switch only when winner is clearly dominant or very confident.
                                winner_count = counts.get(best_cid, 0)
                                stable_count = counts.get(self._stable_class_id, 0)
                                winner_score = scores.get(best_cid, 0.0)
                                stable_score = scores.get(self._stable_class_id, 0.0)
                                confident_switch = (cur_cid == best_cid and cur_conf >= 0.85)
                                dominant_switch = (winner_count >= stable_count + 2 and winner_score >= stable_score + 0.20)
                                if confident_switch or dominant_switch:
                                    self._stable_class_id = best_cid
                                    self._stable_hits = winner_count
                                # else keep previous stable class

                            display_cid = self._stable_class_id if self._stable_class_id is not None else best_cid
                            for item in reversed(self._history):
                                if item["class_id"] == display_cid:
                                    stable = dict(item["result"])
                                    stable["smoothed"] = True
                                    stable["votes"] = len(self._history)
                                    stable["stable_class_id"] = display_cid
                                    break
                        self.last_result = stable
                        self.last_error = None
                        self.last_infer_ms = infer_ms
                        self.last_box = chosen_box
                except Exception as exc:
                    with self.lock:
                        self.last_error = str(exc)

        with self.lock:
            result = self.last_result
            error = self.last_error
            infer_ms = self.last_infer_ms
            box = self.last_box

        overlay = img.copy()
        panel_h = 96 if result else 56
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], panel_h), (10, 25, 45), -1)
        img = cv2.addWeighted(overlay, 0.65, img, 0.35, 0)

        # Draw detected ROI (or center fallback box) mapped back to display frame.
        sx = w / float(pw) if pw else 1.0
        sy = h / float(ph) if ph else 1.0
        draw_box = box if box is not None else (x1, y1, x2, y2)
        rx1, ry1 = int(draw_box[0] * sx), int(draw_box[1] * sy)
        rx2, ry2 = int(draw_box[2] * sx), int(draw_box[3] * sy)
        color = (0, 220, 255)
        if result and float(result.get("confidence", 0.0)) < 0.55:
            color = (0, 180, 255)  # uncertain
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), color, 2)
        label_suffix = " (faible confiance)" if (result and float(result.get("confidence", 0.0)) < 0.55) else ""
        cv2.putText(img, f"Zone analysee{label_suffix}", (rx1, max(20, ry1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        if error:
            cv2.putText(img, f"Erreur: {error[:60]}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 2, cv2.LINE_AA)
        elif result:
            label = result.get("class_name", "?")
            conf = float(result.get("confidence", 0.0)) * 100
            text = f"{label} ({conf:.1f}%)"
            cv2.putText(img, text[:70], (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 230, 255), 2, cv2.LINE_AA)
            topk = result.get("top_k", [])[:3]
            if len(topk) > 1:
                small = " | ".join([f"{t['class_id']}:{t['confidence']*100:.0f}%" for t in topk[1:3]])
                cv2.putText(img, f"Top2-3: {small}", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            status_txt = f"{infer_ms:.1f} ms"
            if result.get("smoothed"):
                status_txt += " | stabilise"
            cv2.putText(img, status_txt, (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, "Initialisation...", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 230, 255), 2, cv2.LINE_AA)

        return frame.from_ndarray(img, format="bgr24")

    def get_last_result(self):
        with self.lock:
            return self.last_result, self.last_error, self.last_infer_ms
