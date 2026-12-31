"""Shared tracking primitives: detections, tracks, a ground-plane Kalman filter, assignment."""
from .model import Detection, KalmanCV, Track, hungarian
from .world import FieldSpec, LITTLE_LEAGUE, REGULATION, SOFTBALL_TEST
