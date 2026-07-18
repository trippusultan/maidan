"""
Team classification via KMeans pixel segmentation.

This reproduces the paper's "Pixel Segmentation with KMeans" step: we crop the
jersey region of each detected player, sample its pixels, and cluster them with
KMeans. The two dominant non-background clusters become the two teams; minority
clusters are treated as goalkeepers/referees. The module is robust to missing
detections and assigns a stable team id per track over time (we classify each
frame and the tracker smooths it).
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

# Lazy import so the module is importable even without sklearn installed.
try:
    from sklearn.cluster import KMeans
except ImportError:  # pragma: no cover
    KMeans = None  # type: ignore


def jersey_crop(frame: np.ndarray, bbox: List[float]) -> np.ndarray:
    """Return a tightly framed upper-body crop (the 'jersey')."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    # top ~55% of the bounding box is torso/shoulders (jersey region)
    cy1 = y1
    cy2 = y1 + int(h * 0.55)
    # inset a little on x to avoid arms/background
    cx1 = x1 + int(w * 0.15)
    cx2 = x2 - int(w * 0.15)
    cy2 = max(cy1 + 1, min(cy2, frame.shape[0]))
    cx2 = max(cx1 + 1, min(cx2, frame.shape[1]))
    return frame[cy1:cy2, cx1:cx2]


def sample_jersey_colors(crop: np.ndarray, n_samples: int = 1500) -> Optional[np.ndarray]:
    if crop.size == 0:
        return None
    pix = crop.reshape(-1, 3).astype(np.float32)
    if pix.shape[0] == 0:
        return None
    if pix.shape[0] > n_samples:
        idx = np.random.choice(pix.shape[0], n_samples, replace=False)
        pix = pix[idx]
    return pix


def is_backgroundish(color: np.ndarray) -> bool:
    """Heuristic: very dark or very light/desaturated pixels are not jerseys."""
    r, g, b = color
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / (mx + 1e-6)
    lum = (r + g + b) / 3.0
    if lum < 40 or lum > 225:
        return True
    if sat < 0.10:
        return True
    return False


class TeamClassifier:
    """
    Per-track team label using jersey color.

    Two modes:
      * Anchor mode (recommended): `team_anchors=[(r,g,b), (r,g,b)]` gives the
        two real jersey colors (e.g. red, blue). Each track's representative
        jersey color is matched to the nearest anchor, so "Red Team" and
        "Blue Team" are deterministic and correct regardless of KMeans order.
      * Cluster mode (default): falls back to the paper's KMeans dominant-
        cluster ranking when no anchors are supplied.
    """

    def __init__(self, n_clusters: int = 4, seed: int = 0,
                 team_anchors: Optional[List[Tuple[int, int, int]]] = None):
        if KMeans is None:
            raise ImportError("scikit-learn is required for team classification (pip install scikit-learn)")
        self.n_clusters = n_clusters
        self._km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=4)
        self.team_anchors = [np.array(a, dtype=np.float32) for a in team_anchors] if team_anchors else None
        self._votes: Dict[int, Counter] = {}
        self._cluster_to_team: Dict[int, int] = {}
        self._calibrated = False

    def classify_crop(self, crop: np.ndarray) -> Optional[int]:
        pix = sample_jersey_colors(crop)
        if pix is None or len(pix) < 10:
            return None
        labels = self._km.fit_predict(pix)
        # representative color per cluster
        cluster_colors = []
        for c in range(self.n_clusters):
            mask = labels == c
            if mask.sum() == 0:
                cluster_colors.append(None)
            else:
                cluster_colors.append(pix[mask].mean(axis=0))
        # rank clusters by presence (the two most 'jersey-like' are teams)
        scored = []
        for c, col in enumerate(cluster_colors):
            if col is None:
                continue
            weight = int((labels == c).sum())
            bg = is_backgroundish(col)
            scored.append((c, weight, bg, col))
        non_bg = [s for s in scored if not s[2]]
        bg = [s for s in scored if s[2]]
        non_bg.sort(key=lambda s: -s[1])
        bg.sort(key=lambda s: -s[1])
        team_clusters = [s[0] for s in non_bg[:2]]
        other_clusters = [s[0] for s in non_bg[2:]] + [s[0] for s in bg]
        if len(team_clusters) >= 2:
            if self.team_anchors is not None:
                # map each team cluster to the nearest anchor color -> team id
                self._cluster_to_team = {}
                used = set()
                for rank, cl in enumerate(team_clusters):
                    col = cluster_colors[cl]
                    # find nearest anchor not yet used
                    best_a, best_d = None, float("inf")
                    for ai, anc in enumerate(self.team_anchors):
                        if ai in used:
                            continue
                        dd = float(np.linalg.norm(col - anc))
                        if dd < best_d:
                            best_d, best_a = dd, ai
                    if best_a is not None:
                        used.add(best_a)
                        self._cluster_to_team[cl] = best_a  # 0 or 1
                for cl in other_clusters:
                    self._cluster_to_team[cl] = 2
                self._calibrated = True
            elif not self._calibrated:
                # lock the mapping: dominant cluster -> team 0, next -> team 1
                self._cluster_to_team = {}
                for rank, cl in enumerate(team_clusters):
                    self._cluster_to_team[cl] = rank
                for cl in other_clusters:
                    self._cluster_to_team[cl] = 2
                self._calibrated = True
        # return this frame's cluster id (caller maps to team)
        return int(labels[len(labels) // 2])  # most central pixel's cluster

    def register(self, track_id: int, cluster: Optional[int]):
        if cluster is None:
            return
        if track_id not in self._votes:
            self._votes[track_id] = Counter()
        self._votes[track_id][cluster] += 1

    def team_of(self, track_id: int) -> int:
        """Stable team id from accumulated votes; default unassigned(3)."""
        if track_id not in self._votes:
            return 3
        best_cluster, _ = self._votes[track_id].most_common(1)[0]
        return self._cluster_to_team.get(best_cluster, 3)

    def reset(self):
        self._votes.clear()
        self._cluster_to_team.clear()
        self._calibrated = False
