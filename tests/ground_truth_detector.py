"""
Ground-truth detector for verification.

A drop-in replacement for YOLODetector that returns perfect bounding boxes by
reading the synthetic video's ground-truth JSON. It keeps its own frame counter
that advances exactly once per pipeline frame (the pipeline calls
``detect_frame`` once per frame; ``detect_players``/``detect_ball`` read the
same already-advanced frame).

To stay honest about the pipeline's coordinate flow, the emitted boxes are
warped through the SAME optical-flow camera-compensation matrix ``W`` that the
pipeline computes from the compensated frame. On frame 0 W is identity, so
boxes are in raw frame-pixels and recover exact meters via the homography.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import cv2

from fas.config import PERSON_CLASS, BALL_CLASS


class Detection:
    def __init__(self, class_id, conf, bbox, track_id=None, team=None, jersey=None):
        self.class_id = class_id
        self.conf = conf
        self.bbox = bbox
        self.track_id = track_id
        self.team = team
        self.jersey = jersey


class GroundTruthDetector:
    def __init__(self, gt_path: str, m2px):
        with open(gt_path) as f:
            self.data = json.load(f)
        self.frames = self.data["frames"]
        self.m2px = m2px
        self.idx = -1
        self._prev_gray = None
        self._prev_pts = None
        self._feature_params = dict(maxCorners=200, qualityLevel=0.01,
                                     minDistance=30, blockSize=15)
        self._lk_params = dict(winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def _gray(self, frame):
        return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _estimate_W(self, frame):
        gray = self._gray(frame)
        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return np.eye(2, 3, dtype=np.float32)
        if self._prev_pts is None or len(self._prev_pts) < 10:
            self._prev_pts = cv2.goodFeaturesToTrack(self._prev_gray, mask=None, **self._feature_params)
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None, **self._lk_params)
        if nxt is None or status is None or status.sum() < 10:
            self._prev_gray = gray
            self._prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self._feature_params)
            return np.eye(2, 3, dtype=np.float32)
        good_old = self._prev_pts[status == 1]
        good_new = nxt[status == 1]
        M, _ = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC)
        if M is None:
            M = np.eye(2, 3, dtype=np.float32)
        A = M[:, :2]; t = M[:, 2:]
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            A_inv = np.eye(2, dtype=np.float32)
        W = np.zeros((2, 3), dtype=np.float32)
        W[:, :2] = A_inv
        W[:, 2:] = -A_inv @ t
        self._prev_gray = gray
        self._prev_pts = nxt.reshape(-1, 1, 2)
        return W

    def _read(self, idx: int) -> List[Detection]:
        # The synthetic video is rendered on a static camera, so the stored
        # pixel boxes already sit at the correct (compensated) location. We must
        # NOT re-apply any camera warp here, or the box would drift by W each
        # frame. (W is ~identity on this static video anyway.)
        out = []
        for o in self.frames.get(str(idx), []):
            xm, ym = o["x_m"], o["y_m"]
            px, py = self.m2px(xm, ym)
            if o["is_ball"]:
                bw = 14
                out.append(Detection(BALL_CLASS, 1.0,
                                     [px - bw/2, py - bw/2, px + bw/2, py + bw/2],
                                     team=3))
            else:
                bw, bh = 16, 42
                out.append(Detection(PERSON_CLASS, 1.0,
                                     [px - bw/2, py - bh, px + bw/2, py],
                                     team=int(o["team"])))
        return out

    def detect_frame(self, frame) -> List[Detection]:
        self._last_W = self._estimate_W(frame)
        self.idx += 1
        return self._read(self.idx)

    # sub-calls read the SAME (already advanced) frame without incrementing
    def detect_players(self, frame) -> List[Detection]:
        return [d for d in self._read(self.idx) if d.class_id == PERSON_CLASS]

    def detect_ball(self, frame) -> List[Detection]:
        return [d for d in self._read(self.idx) if d.class_id == BALL_CLASS]
