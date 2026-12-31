"""
Shared data contract + core algorithms for the post-processing tracking pipeline.
Every phase reads/writes these objects, so the interface is fixed here.

  Detection  — one person in one frame (pixels + field feet + optional attrs)
  Track      — a tracklet: ordered detections + a Kalman state + identity attributes
  KalmanCV   — 2D constant-velocity filter in FIELD FEET (the whole point: track in feet)
  hungarian  — min-cost assignment (scipy-free); tested against brute force
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Detection:
    frame: int
    box: tuple                      # (x1,y1,x2,y2) pixels
    conf: float
    foot_px: Optional[tuple] = None # (u,v) box bottom-center = ground contact
    field: Optional[tuple] = None   # (x,y) feet after homography
    team: Optional[int] = None      # 0/1 after Phase 2
    embed: Optional[np.ndarray] = None  # ReID embedding (optional)

    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class KalmanCV:
    """Constant-velocity Kalman on the ground plane. state = [x, y, vx, vy] (feet, feet/frame)."""
    def __init__(self, xy, q=3.0, r=3.0):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0], float)
        self.P = np.diag([r, r, 400.0, 400.0]).astype(float)
        self.q = float(q); self.r = float(r)
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]], float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.G @ (self.q * np.eye(2)) @ self.G.T
        return self.x[:2].copy()

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.r * np.eye(2)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()


@dataclass
class Track:
    id: int
    dets: List[Detection] = field(default_factory=list)
    kf: Optional[KalmanCV] = None
    team: Optional[int] = None
    role: Optional[str] = None
    number: Optional[int] = None
    number_conf: float = 0.0
    player_id: Optional[str] = None     # roster bind (Phase 5)
    last_frame: int = -1
    _lost: int = 0

    def add(self, det: Detection):
        self.dets.append(det); self.last_frame = det.frame; self._lost = 0

    def field_xy(self):
        return self.kf.pos if self.kf is not None else np.array(self.dets[-1].field, float)

    def field_track(self):
        return np.array([d.field for d in self.dets if d.field is not None], float)

    def duration(self):
        return (self.dets[-1].frame - self.dets[0].frame) if self.dets else 0


def hungarian(cost):
    """Minimum-cost assignment for a (possibly rectangular) cost matrix.
    Returns (rows, cols): row i matched to col cols[i]. Padded internally to square.
    O(n^3) potentials method (Jonker-Volgenant style). scipy-free."""
    cost = np.asarray(cost, float)
    if cost.size == 0:
        return np.array([], int), np.array([], int)
    n, m = cost.shape
    sz = max(n, m)
    pad = cost.max() - cost.min() + 1.0
    a = np.full((sz, sz), (cost.max() if cost.size else 0.0) + pad, float)
    a[:n, :m] = cost
    INF = float("inf")
    u = np.zeros(sz + 1); v = np.zeros(sz + 1)
    p = np.zeros(sz + 1, int); way = np.zeros(sz + 1, int)
    for i in range(1, sz + 1):
        p[0] = i; j0 = 0
        minv = np.full(sz + 1, INF); used = np.zeros(sz + 1, bool)
        while True:
            used[j0] = True; i0 = p[j0]; delta = INF; j1 = -1
            for j in range(1, sz + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(sz + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    col_for_row = np.full(sz, -1, int)
    for j in range(1, sz + 1):
        if p[j] - 1 < sz:
            col_for_row[p[j] - 1] = j - 1
    rows, cols = [], []
    for i in range(n):
        c = col_for_row[i]
        if 0 <= c < m:
            rows.append(i); cols.append(c)
    return np.array(rows, int), np.array(cols, int)
