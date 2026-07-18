"""
Global configuration for the Football Analysis System (FAS).

Holds tunable constants, class labels, and helper functions shared across
detection, tracking, team classification, metrics, and visualization.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ----- Repo / asset locations ----------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ----- Detection -------------------------------------------------------------
# YOLO class ids we care about (COCO scheme):
#   0 = person, 32 = sports ball
PERSON_CLASS = 0
BALL_CLASS = 32

# IoU / confidence thresholds
DET_CONF_THRESHOLD = 0.35      # min confidence for a detection to be kept
TRACK_IOU_THRESHOLD = 0.30     # IoU gate for SORT frame-to-frame association
TRACK_MAX_AGE = 30             # frames a track may go unmatched before deletion
TRACK_MIN_HITS = 3             # frames before a track is considered "confirmed"
TRACK_MAX_MISSED_FOR_BALL = 12 # ball is small/fast -> allow longer gaps

# ----- Team classification (KMeans) -----------------------------------------
# We cluster jersey-region pixels into N clusters, then use the 2 dominant
# (non-background) clusters as the two teams; goalkeepers / referees are the
# minority clusters.
KMEANS_N_CLUSTERS = 4
KMEANS_JERSEY_SAMPLE_PIXELS = 1500  # pixels sampled from the jersey bbox crop

# ----- Field model (perspective transform) ---------------------------------
# A standard 11v11 pitch is 105m x 68m.
REAL_FIELD_LENGTH_M = 105.0   # along x
REAL_FIELD_WIDTH_M = 68.0     # along y

# ----- Speed / distance ------------------------------------------------------
FPS_DEFAULT = 30.0            # used when a video does not expose an fps value
SMOOTH_WINDOW = 5            # EMA / moving-average window for speed smoothing

# ----- Outputs ---------------------------------------------------------------
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# ----- Team colour palette (for annotations / plots) -------------------------
# Team A = red, Team B = blue (matches the requested heatmap colours).
TEAM_COLORS = {
    0: (40, 60, 220),      # team A - RED  (BGR)
    1: (220, 60, 40),      # team B - BLUE (BGR)
    2: (240, 200, 60),     # goalkeepers / others - yellow
    3: (150, 150, 150),    # referee / unassigned - grey
}
TEAM_NAMES = {
    0: "Red Team",
    1: "Blue Team",
    2: "GK/Other",
    3: "Referee",
}
BALL_COLOR = (255, 255, 255)

# Detections smaller than this area (px^2) are dropped. This removes far-away
# ball boys, cameramen, and noise that YOLO flags as 'person'.
MIN_PERSON_AREA_PX2 = 400.0


@dataclass
class AnalysisConfig:
    """Runtime configuration controlling the whole pipeline."""
    model_name: str = "yolov5s"          # ultralytics YOLOv5 checkpoint or .pt path
    ball_model_name: str = "yolov5s"     # optional separate ball model
    conf: float = DET_CONF_THRESHOLD
    iou: float = 0.45
    device: str = "cpu"
    fps: float = FPS_DEFAULT
    out_dir: str = DEFAULT_OUTPUT_DIR
    # 4 source points (image px) -> 4 real-world metric points (pitch corners)
    # If None, an automatic homography is estimated from a default broadcast view.
    src_points: List[List[float]] | None = None
    dst_points: List[List[float]] | None = None
    measure_pitch_dims: tuple = (REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M)
    kmeans_clusters: int = KMEANS_N_CLUSTERS
    save_video: bool = True
    draw_heatmap: bool = True
    # homography source frame index used to (auto) estimate the transform
    calib_frame: int = 0
    roster: Optional["Roster"] = None   # real-name mapping (see Roster)
    team_anchors: Optional[List[Tuple[int, int, int]]] = None  # [(r,g,b),(r,g,b)] team jersey colors
    extra: Dict = field(default_factory=dict)

    def resolve_paths(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)


# Convenience: a default broadcast-camera homography for a 105x68 pitch.
# These points map a commonly-seen "top-down-ish" broadcast frame to the pitch.
# They are deliberately a reasonable default; the UI lets the user override them.
DEFAULT_SRC_POINTS = [
    [320, 470],   # top-left  (near corner)
    [960, 470],   # top-right
    [1180, 700],  # bottom-right
    [100, 700],   # bottom-left
]
DEFAULT_DST_POINTS = [
    [0.0, 0.0],
    [REAL_FIELD_LENGTH_M, 0.0],
    [REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M],
    [0.0, REAL_FIELD_WIDTH_M],
]


@dataclass
class Roster:
    """
    Maps a player's (team, jersey_number) to a real name.

    CSV format (header required):
        team,jersey,name
        red,10,Lionel Messi
        blue,7,Cristiano Ronaldo
        red,1,Jan Oblak
    team is 'red' or 'blue' (or 0/1). If no roster is provided, players are
    labelled "Red #10" / "Blue #7" using the jersey number YOLO detects.
    """
    names: Dict = field(default_factory=dict)   # (team_id, jersey) -> name
    team_label: Dict = field(default_factory=lambda: {0: "Red", 1: "Blue"})

    def label(self, team_id: int, jersey) -> str:
        key = (team_id, jersey)
        if key in self.names:
            return self.names[key]
        j = f"#{jersey}" if jersey else ""
        return f"{self.team_label.get(team_id, 'Team')} {j}".strip()

    @staticmethod
    def load(path: str) -> "Roster":
        import csv
        r = Roster()
        team_map = {"red": 0, "blue": 1, "0": 0, "1": 1, 0: 0, 1: 1}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                team = team_map.get((row.get("team") or "").strip().lower(), 0)
                try:
                    jersey = int(float(row.get("jersey") or -1))
                except ValueError:
                    jersey = -1
                name = (row.get("name") or "").strip()
                if name:
                    r.names[(team, jersey)] = name
        return r
