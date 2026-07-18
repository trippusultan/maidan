"""
SORT-lite Kalman tracker.

A compact, dependency-free implementation of the classic SORT (Simple Online
and Realtime Tracking) algorithm: a constant-velocity Kalman filter per track +
hungarian IoU matching. This provides the paper's "tracking with deep-learning
models" step (we use a robust CV tracker; the paper also mentions optical-flow
based association, which is handled separately by the camera-motion module).

It tracks both players and the ball, with separate age tolerances because the
ball is small and fast.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import PERSON_CLASS, BALL_CLASS

# Use scipy if available (pure, no build), else fall back to a greedy matcher.
try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


def iou(boxA: np.ndarray, boxB: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    areaA = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    areaB = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (areaA + areaB - inter)


class KalmanBoxTracker:
    """Tracks one object's bounding box with a constant-velocity Kalman filter."""

    def __init__(self, bbox: np.ndarray, track_id: int, is_ball: bool = False):
        # state: [x1, y1, x2, y2, vx1, vy1, vx2, vy2]
        dt = 1.0
        F = np.eye(8)
        for i in range(4):
            F[i, i + 4] = dt
        self.F = F
        # measurement matrix: we observe [x1,y1,x2,y2]
        self.H = np.zeros((4, 8))
        for i in range(4):
            self.H[i, i] = 1.0
        self.P = np.eye(8) * 10.0
        self.R = np.eye(4) * 1.0
        self.Q = np.eye(8) * 0.01
        self.x = np.concatenate([bbox, np.zeros(4)]).astype(np.float64)
        self.id = track_id
        self.is_ball = is_ball
        self.age = 0
        self.hits = 0
        self.time_since_update = 0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.x[:4]

    def update(self, bbox: np.ndarray):
        z = bbox.astype(np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.hits += 1
        self.age += 1

    @property
    def bbox(self) -> np.ndarray:
        return self.x[:4]


class Tracker:
    def __init__(self, iou_threshold: float = 0.10, max_age: int = 30,
                 min_hits: int = 3, ball_max_age: int = 12,
                 max_center_dist: float = 20.0):
        """
        max_center_dist: max allowed center displacement (px) between frames for
            a match to be accepted. Set to a physically plausible per-frame
            movement: at 30fps a sprinting player covers ~0.4 m (~4 px at our
            ~10 px/m); the loose 120 px default let crossing players swap
            identities and produce impossible speeds.
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.ball_max_age = ball_max_age
        self.max_center_dist = max_center_dist  # px: reject matches beyond this
        self.tracks: Dict[int, KalmanBoxTracker] = {}
        self._next_id = 1

    def _match(self, det_boxes: List[np.ndarray], det_is_ball: List[bool]) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        trk_ids = list(self.tracks.keys())
        if not trk_ids or not det_boxes:
            return [], list(range(len(det_boxes))), trk_ids
        cost = np.zeros((len(trk_ids), len(det_boxes)))
        for i, tid in enumerate(trk_ids):
            pb = self.tracks[tid].predict()
            pb_c = self._center(pb)
            for j, db in enumerate(det_boxes):
                # only match same kind (ball<->ball, player<->player)
                if det_is_ball[j] != self.tracks[tid].is_ball:
                    cost[i, j] = 0.0
                    continue
                # center-distance gate: reject far matches to avoid identity swaps
                db_c = self._center(db)
                max_dist = self.max_center_dist
                if self.tracks[tid].is_ball:
                    max_dist = max_dist * 2.5  # ball moves faster
                d = float(np.linalg.norm(pb_c - db_c))
                if d > max_dist:
                    cost[i, j] = 0.0
                    continue
                # Affinity = best of IoU and a normalized center-distance term.
                # IoU-only matching fails when small/fast boxes don't overlap
                # frame-to-frame, which fragments tracks and inflates speeds.
                iou_v = iou(pb, db)
                # Quadratic falloff on distance so the *nearest* predicted track
                # dominates at crossings (breaks the metric ties that cause
                # one-frame identity swaps between players passing through each
                # other). This is the key fix for spurious >40 km/h spikes.
                dist_aff = (1.0 - (d / max_dist)) ** 2
                cost[i, j] = max(iou_v, dist_aff)
        matched, unmatched_det = [], []
        if _HAVE_SCIPY:
            ri, ci = linear_sum_assignment(-cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < self.iou_threshold:
                    unmatched_det.append(c)
                else:
                    matched.append((trk_ids[r], c))
            for c in range(len(det_boxes)):
                if c not in ci:
                    unmatched_det.append(c)
        else:
            # greedy fallback
            used = set()
            order = np.dstack(np.unravel_index(np.argsort(-cost.ravel()), cost.shape))[0]
            for r, c in order:
                if r in used or c in used:
                    continue
                if cost[r, c] >= self.iou_threshold:
                    matched.append((trk_ids[r], int(c)))
                    used.add(r)
                    used.add(c)
            for c in range(len(det_boxes)):
                if c not in used:
                    unmatched_det.append(c)
        unmatched_trk = [tid for tid in trk_ids if all(tid != m[0] for m in matched)]
        return matched, unmatched_det, unmatched_trk

    @staticmethod
    def _center(b):
        return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0], dtype=np.float64)

    def update(self, detections, is_ball=None) -> List[dict]:
        """
        detections: list of Detection objects (from detection.py)
        is_ball: callable(Detection)->bool to identify the ball
        Returns list of dicts: {id, bbox, class_id, age, hits}
        """
        dets = detections
        det_boxes = [np.asarray(d.bbox, dtype=np.float64) for d in dets]
        det_ball = [bool(is_ball(d)) if is_ball else False for d in dets]
        matched, unmatched_det, unmatched_trk = self._match(det_boxes, det_ball)

        for tid, di in matched:
            self.tracks[tid].update(det_boxes[di])
            dets[di].track_id = tid

        for di in unmatched_det:
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = KalmanBoxTracker(det_boxes[di], tid, is_ball=det_ball[di])
            dets[di].track_id = tid

        # remove stale tracks (use per-track size to pick the age budget)
        for tid in unmatched_trk:
            t = self.tracks[tid]
            budget = self.ball_max_age if t.is_ball else self.max_age
            if t.time_since_update > budget:
                del self.tracks[tid]

        out = []
        for tid, t in self.tracks.items():
            if t.hits >= self.min_hits or t.time_since_update == 0:
                out.append(dict(id=tid, bbox=t.bbox.tolist(),
                                class_id=(BALL_CLASS if t.is_ball else PERSON_CLASS),
                                age=t.age, hits=t.hits))
        return out
