"""
Football Analysis System (FAS)

An advanced football analytics pipeline combining:
  * YOLOv5 object detection (players, referees, ball)
  * KMeans jersey-colour team classification
  * Optical-flow camera-motion compensation
  * SORT Kalman tracking
  * Perspective transform (pixels -> real-world meters)
  * Speed / distance / possession metrics
  * Visualization (overlay, trajectories, heatmaps, charts)

Based on: "Advanced Football Analysis System Using Machine Learning,
Computer Vision, and Deep Learning Techniques", IRJMETS, Nov 2024.
"""
from .config import AnalysisConfig, PERSON_CLASS, BALL_CLASS
from .detection import YOLODetector, Detection
from .tracker import Tracker
from .team_classification import TeamClassifier
from .camera_motion import CameraMotionEstimator
from .perspective import PitchTransformer
from .metrics import MetricsEngine
from .visualization import (
    draw_detections, build_heatmap, draw_trajectories_on_pitch, make_charts
)

__all__ = [
    "AnalysisConfig", "PERSON_CLASS", "BALL_CLASS",
    "YOLODetector", "Detection", "Tracker",
    "TeamClassifier", "CameraMotionEstimator", "PitchTransformer",
    "MetricsEngine", "draw_detections", "build_heatmap",
    "draw_trajectories_on_pitch", "make_charts",
]
