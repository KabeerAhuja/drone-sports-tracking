"""
Layer 3 — Feet-native tracking.

Tracks players in FIELD FEET (Layer-1 homography + Layer-2 detections). Each track is a
constant-velocity Kalman on the ground plane; association is a gated Hungarian match where the
gate is a PHYSICAL SPEED CEILING: a human covers at most max_speed ft/s, so over (1+lost) frames
they can move at most max_speed/fps*(1+lost) feet (+ a measurement-noise floor). This gate is
correct everywhere on the ground plane, unlike a pixel gate that perspective distorts.

This layer is pure MOTION tracking (no appearance/isolation yet) -> clean IDs for separated
players + physically-valid trajectories. Crossing/occlusion robustness comes in L8/L10.

  tr = FeetTracker(); for (frame, field_dets) in ...: tr.step(frame, field_dets); tracks = tr.finish()
  field_dets item: {"frame":int, "field":(x,y), "box":(x1,y1,x2,y2), "foot_px":(u,v)}
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracking.model import KalmanCV, hungarian

BIG = 1e6

class FTrack:
    def __init__(self, tid, det, q, r):
        self.id = tid; self.kf = KalmanCV(det["field"], q, r)
        self.dets = [det]; self.lost = 0; self.hits = 1
        self.first = det["frame"]; self.last = det["frame"]
    def add(self, det):
        self.kf.update(det["field"]); self.dets.append(det)
        self.lost = 0; self.hits += 1; self.last = det["frame"]

class FeetTracker:
    def __init__(self, fps=25, max_speed=25.0, noise=5.0, max_lost=50, min_hits=5,
                 q=2.0, r=4.0, gate_cap=30.0, hi_conf=0.35):
        self.vpf = max_speed / fps          # ft per frame ceiling (25/25 = 1.0)
        self.noise = noise                  # measurement-noise floor (ft)
        self.gate_cap = gate_cap            # hard cap: never match across > this (ft) even after long coasting
        self.hi = hi_conf                   # two-stage split: >=hi can spawn, <hi only continues
        self.max_lost = max_lost; self.min_hits = min_hits; self.q = q; self.r = r
        self.active = []; self.finished = []; self._n = 0

    def _gate(self, lost):
        return min(self.noise + self.vpf * (1 + lost), self.gate_cap)

    def _associate(self, tracks, dets):
        """gated Hungarian (feet) between tracks and dets -> [(track_idx, det_idx), ...]."""
        if not tracks or not dets:
            return []
        C = np.full((len(tracks), len(dets)), BIG)
        for i, t in enumerate(tracks):
            g = self._gate(t.lost); px, py = t.kf.pos
            for j, d in enumerate(dets):
                dist = float(np.hypot(px - d["field"][0], py - d["field"][1]))
                if dist <= g:
                    C[i, j] = dist
        r, c = hungarian(C)
        return [(int(i), int(j)) for i, j in zip(r, c) if C[i, j] < BIG]

    def step(self, frame, dets):
        """Two-stage (ByteTrack-style): HIGH-conf dets match + may spawn; LOW-conf dets only
        continue tracks the high pass missed -> bridges rough patches without spawning junk."""
        for t in self.active:
            t.kf.predict()
        hi_d = [d for d in dets if d.get("conf", 1.0) >= self.hi]
        lo_d = [d for d in dets if d.get("conf", 1.0) < self.hi]
        matched_t, matched_hi = set(), set()
        for i, j in self._associate(self.active, hi_d):            # stage 1: high-conf vs all active
            self.active[i].add(hi_d[j]); matched_t.add(i); matched_hi.add(j)
        rem = [i for i in range(len(self.active)) if i not in matched_t]
        for k, j in self._associate([self.active[i] for i in rem], lo_d):   # stage 2: leftovers vs low-conf
            self.active[rem[k]].add(lo_d[j]); matched_t.add(rem[k])
        for i, t in enumerate(self.active):
            if i not in matched_t:
                t.lost += 1
        for j, d in enumerate(hi_d):                               # spawn only from unmatched HIGH-conf
            if j not in matched_hi:
                self.active.append(FTrack(self._n, d, self.q, self.r)); self._n += 1
        keep = []
        for t in self.active:
            (self.finished if t.lost > self.max_lost else keep).append(t)
        self.active = keep

    def finish(self):
        self.finished += self.active; self.active = []
        return [t for t in self.finished if t.hits >= self.min_hits]
