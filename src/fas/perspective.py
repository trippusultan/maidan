"""
Perspective transformation utilities.

Maps image pixel coordinates to real-world pitch coordinates (meters) using a
homography estimated from 4 source/4 destination correspondences. This is the
"perspective transformation" step in the paper that lets us measure distance and
speed in real-world units instead of pixels.
"""
from __future__ import annotations

import numpy as np
import cv2

from .config import (
    DEFAULT_SRC_POINTS,
    DEFAULT_DST_POINTS,
    REAL_FIELD_LENGTH_M,
    REAL_FIELD_WIDTH_M,
)


def estimate_homography(src_pts, dst_pts):
    """Return a 3x3 homography mapping src (px) -> dst (meters)."""
    src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(dst_pts, dtype=np.float32).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return H


class PitchTransformer:
    """Converts image points <-> pitch-meter points via homography."""

    def __init__(self, src_pts=None, dst_pts=None, pitch_dims=None):
        self.src_pts = src_pts if src_pts is not None else DEFAULT_SRC_POINTS
        self.dst_pts = dst_pts if dst_pts is not None else DEFAULT_DST_POINTS
        if pitch_dims is not None:
            L, W = pitch_dims
            self.dst_pts = [[0, 0], [L, 0], [L, W], [0, W]]
        self.H = estimate_homography(self.src_pts, self.dst_pts)
        # Inverse for drawing pitch lines on the frame if needed.
        self.H_inv = np.linalg.inv(self.H) if self.H is not None else None

    def image_to_pitch(self, pts):
        """pts: (N,2) image points -> (N,2) pitch-meter points."""
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.H)
        return out.reshape(-1, 2)

    def pitch_to_image(self, pts):
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(pts, self.H_inv)
        return out.reshape(-1, 2)

    def meters_per_pixel_at(self, image_point):
        """
        Approximate local scale (m/px) near a point by measuring how a small
        displacement in x and y maps into meters. Useful for sanity checks.
        """
        p = np.asarray(image_point, dtype=np.float32)
        d = 10.0
        base = self.image_to_pitch([p])
        dx = self.image_to_pitch([[p[0] + d, p[1]]])
        dy = self.image_to_pitch([[p[0], p[1] + d]])
        sx = np.linalg.norm(dx - base) / d
        sy = np.linalg.norm(dy - base) / d
        return float((sx + sy) / 2.0)


def default_transformer(pitch_dims=(REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M)):
    return PitchTransformer(pitch_dims=pitch_dims)
