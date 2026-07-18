"""
Object detection module.

Wraps an Ultralytics YOLOv5 model to detect players (person) and the ball
(sports ball). A separate, optional football-specific model can be supplied for
the ball; otherwise we rely on the COCO 'sports ball' class. This mirrors the
paper's "Object Detection with YOLOv5" step.

We also:
  * drop tiny 'person' boxes (far-away ball boys / cameramen / noise)
  * attempt a lightweight jersey-number read (template match against rendered
    digits) so players can be labelled by number when no roster is supplied.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .config import PERSON_CLASS, BALL_CLASS, MIN_PERSON_AREA_PX2


@dataclass
class Detection:
    """A single detection for one frame."""
    class_id: int
    conf: float
    bbox: List[float]          # [x1, y1, x2, y2] in image px
    track_id: Optional[int] = None
    team: Optional[int] = None
    jersey: Optional[int] = None


def _digit_templates() -> dict:
    """Render 0-9 as small binary templates once."""
    import cv2
    tmpl = {}
    for d in range(10):
        img = np.zeros((32, 22), dtype=np.uint8)
        cv2.putText(img, str(d), (2, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, 255, 2, cv2.LINE_AA)
        tmpl[d] = img
    return tmpl


def read_jersey_number(crop: np.ndarray) -> Optional[int]:
    """
    Heuristic jersey-number reader. Looks at the upper-centre of a player's
    torso crop and template-matches digits. Returns an int 0-99 or None.
    This is a best-effort OCR; a production system would use a trained OCR
    model. Labels fall back to "no number" when this fails.
    """
    import cv2
    if crop is None or crop.size == 0:
        return None
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    except Exception:
        return None
    h, w = gray.shape
    band = gray[int(h * 0.15):int(h * 0.6), :]
    if band.size == 0:
        return None
    _, bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 20:
        return None
    x, y, cw, ch = cv2.boundingRect(c)
    digit_roi = cv2.resize(bw[y:y + ch, x:x + cw], (22, 32))
    templates = _digit_templates()
    best, best_d = None, -1
    for d, t in templates.items():
        t = cv2.resize(t, (22, 32))
        score = cv2.matchTemplate(digit_roi, t, cv2.TM_CCOEFF_NORMED)[0, 0]
        if score > best_d:
            best_d, best = score, d
    if best is not None and best_d > 0.4:
        return best
    return None


class YOLODetector:
    """Thin wrapper around ultralytics YOLOv5 for player + ball detection."""

    def __init__(self, model_name: str = "yolov5s", ball_model_name: Optional[str] = None,
                 conf: float = 0.35, iou: float = 0.45, device: str = "cpu",
                 min_person_area: float = MIN_PERSON_AREA_PX2):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "ultralytics is required for detection. Install with: "
                "pip install ultralytics"
            ) from e

        model_name = model_name if model_name.endswith((".pt", ".onnx", ".engine")) else model_name + ".pt"
        ball_model_name = (ball_model_name if (ball_model_name is None or ball_model_name.endswith((".pt", ".onnx", ".engine")))
                           else ball_model_name + ".pt")
        self.model = YOLO(model_name)
        self.ball_model = YOLO(ball_model_name) if ball_model_name else None
        self.conf = conf
        self.iou = iou
        self.device = device
        self.min_person_area = min_person_area

    @staticmethod
    def _to_detections(result, wanted_classes):
        dets = []
        boxes = result.boxes
        if boxes is None:
            return dets
        for i in range(len(boxes)):
            cid = int(boxes.cls[i].item())
            if cid not in wanted_classes:
                continue
            c = float(boxes.conf[i].item())
            xyxy = boxes.xyxy[i].tolist()
            dets.append(Detection(class_id=cid, conf=c, bbox=[float(v) for v in xyxy]))
        return dets

    def detect_players(self, frame: np.ndarray) -> List[Detection]:
        res = self.model.predict(frame, conf=self.conf, iou=self.iou,
                                 classes=[PERSON_CLASS], device=self.device,
                                 verbose=False)[0]
        dets = self._to_detections(res, {PERSON_CLASS})
        kept = []
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            if (x2 - x1) * (y2 - y1) >= self.min_person_area:
                kept.append(d)
        return kept

    def detect_ball(self, frame: np.ndarray) -> List[Detection]:
        if self.ball_model is not None:
            res = self.ball_model.predict(frame, conf=self.conf, iou=self.iou,
                                          device=self.device, verbose=False)[0]
            return self._to_detections(res, {BALL_CLASS})
        res = self.model.predict(frame, conf=self.conf, iou=self.iou,
                                 classes=[BALL_CLASS], device=self.device,
                                 verbose=False)[0]
        return self._to_detections(res, {BALL_CLASS})

    def detect_frame(self, frame: np.ndarray) -> List[Detection]:
        """Detect players and ball together, ball first (smaller)."""
        players = self.detect_players(frame)
        balls = self.detect_ball(frame)
        return players + balls
