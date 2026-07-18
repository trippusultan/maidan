"""
Camera-motion compensation using sparse optical flow.

Football broadcast cameras pan/zoom, which makes raw player pixel positions
unstable. We estimate the global camera motion between consecutive frames using
good-features-to-track + Lucas-Kanade optical flow, then warp the current frame
back toward the previous frame's viewpoint before detection/tracking. This is
the paper's "Optical Flow for Camera Movement" step and keeps tracking stable.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import cv2


class CameraMotionEstimator:
    def __init__(self, feature_params: Optional[dict] = None,
                 lk_params: Optional[dict] = None):
        self.feature_params = feature_params or dict(
            maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=15)
        self.lk_params = lk_params or dict(
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def reset(self):
        self.prev_gray = None
        self.prev_pts = None

    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        Return a 2x3 affine matrix M that, when applied to the *current* frame,
        best aligns it to the previous frame (i.e. invert camera motion).
        If insufficient data, returns the identity transform.
        """
        gray = self._gray(frame)
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
            return np.eye(2, 3, dtype=np.float32)

        if self.prev_pts is None or len(self.prev_pts) < 10:
            self.prev_pts = cv2.goodFeaturesToTrack(self.prev_gray, mask=None, **self.feature_params)

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, **self.lk_params)
        if next_pts is None or status is None or status.sum() < 10:
            # no good flow; keep identity
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
            return np.eye(2, 3, dtype=np.float32)

        good_old = self.prev_pts[status == 1]
        good_new = next_pts[status == 1]

        # Estimate affine (rigid-ish) transform: new = M * old  (camera motion)
        M, _ = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC)
        if M is None:
            M = np.eye(2, 3, dtype=np.float32)

        # We want to WARP the current frame back to the previous viewpoint:
        # previous ~= M * current  ->  current ~= M^{-1} * previous
        # So the compensating warp W = inverse(M) applied to current.
        A = M[:, :2]
        t = M[:, 2:]
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            A_inv = np.eye(2, dtype=np.float32)
        W = np.zeros((2, 3), dtype=np.float32)
        W[:, :2] = A_inv
        W[:, 2:] = -A_inv @ t

        self.prev_gray = gray
        self.prev_pts = next_pts.reshape(-1, 1, 2)
        return W

    @staticmethod
    def apply(frame: np.ndarray, M: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
