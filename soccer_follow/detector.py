"""The ball detector. One implementation, used offline and in flight.

Everything in here was measured from the 2026-09-05 footage, not guessed.
See config.BALL_HSV for the numbers and why they are what they are.

The failure this file exists to prevent: an earlier version used a low
brightness floor and a local search window with no plausibility check. It
locked onto a sunlit patch of dry grass ~50 px from the ball, re-found that
same patch every frame, and reported a 100% detection rate while tracking
nothing. A tracker that cannot admit it is lost will fly the drone at a weed
with total confidence. Hence: an absolute floor set above the grass, a
relative contrast test inside the window, and a jump/size sanity check that
forces a full re-scan the instant the lock stops making sense.
"""
import math
import cv2
import numpy as np
import config


class BallDetector:
    # A thresholded blob is the BRIGHT part of the ball, so ranges taken from
    # it need config.D_SCALE. A detector that returns a real bounding box
    # (yolo_detector.py) sets this to 1.0.
    d_scale = config.D_SCALE

    """Find the ball. Returns dict(cx, cy, d, ...) or None.

    d is the THRESHOLDED blob diameter in pixels. It is smaller than the ball;
    config.D_SCALE converts it before any range is computed.
    """

    def __init__(self, **overrides):
        p = dict(config.BALL_HSV)
        p.update(overrides)
        self.p = p
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last = None          # (cx, cy, d)
        self.misses = 0
        self.v_min_used = p["v_min"]

    # -- public ----------------------------------------------------------
    def reset(self):
        self.last = None
        self.misses = 0

    def seed(self, frame, xy=None):
        """Optional hint. The detector does not need one, but if you have a
        click from the operator it saves the first global scan."""
        if xy:
            self.last = (float(xy[0]), float(xy[1]), 20.0)
            self.misses = 0

    def update(self, frame):
        """Live-tracker interface: returns (cx, cy, diameter) or None."""
        b = self.detect(frame)
        return (b["cx"], b["cy"], b["d"]) if b else None

    def detect(self, bgr):
        p = self.p
        H, W = bgr.shape[:2]

        # 1. local window around the last hit, with a looser brightness floor
        #    (context earns that) but a contrast test and a sanity check.
        if self.last is not None and self.misses < p["max_miss"]:
            cx, cy, d = self.last
            w = max(70.0, p["window_scale"] * d)
            x0 = int(max(0, cx - w)); x1 = int(min(W, cx + w))
            y0 = int(max(0, cy - w)); y1 = int(min(H, cy + w))
            cands = self._candidates(bgr[y0:y1, x0:x1], (x0, y0),
                                     p["v_min_local"], p["v_margin_local"])
            if cands:
                best = min(cands, key=lambda c: (c["cx"] - cx) ** 2
                                              + (c["cy"] - cy) ** 2
                                              + 9.0 * (c["d"] - d) ** 2)
                jump = math.hypot(best["cx"] - cx, best["cy"] - cy)
                ratio = max(best["d"], d) / max(1e-6, min(best["d"], d))
                if jump <= 6.0 * d and ratio <= 2.5:
                    self.last = (best["cx"], best["cy"], 0.8 * d + 0.2 * best["d"])
                    self.misses = 0
                    best["mode"] = "local"
                    return best

        # 2. full-frame scan at the strict floor
        cands = self._candidates(bgr, (0, 0), None, None)
        if cands:
            best = max(cands, key=lambda c: c["circ"] * c["fill"] * c["area"])
            self.last = (best["cx"], best["cy"], best["d"])
            self.misses = 0
            best["mode"] = "global"
            return best

        self.misses += 1
        return None

    # -- internals -------------------------------------------------------
    def _candidates(self, bgr, offset, v_min, v_margin):
        """Blobs that could be the ball.

        v_min is an absolute brightness floor. v_margin, when given, is a
        RELATIVE one: the blob must be this much brighter than the median of
        the patch it sits in. Relative is what actually separates ball from
        grass -- an absolute floor low enough to survive shadow is also low
        enough to admit sunlit dry grass, but the ball is always the
        brightest thing in its own neighbourhood.
        """
        p = self.p
        if bgr.size == 0:
            return []
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        V = hsv[:, :, 2]
        bg = float(np.median(V))
        if v_min is None:
            # Adaptive global floor. A fixed 225 was measured in direct sun and
            # is simply unreachable indoors -- the ball is the brightest thing
            # in the room and still only reads ~170, so a fixed floor sees
            # nothing and the tracker reports NO_LOCK forever. Keying off the
            # frame's own median makes the same rule work in both places.
            v_min = int(min(p["v_min"],
                            max(p["v_min_floor"], bg + p["v_margin_global"])))
        self.v_min_used = v_min
        m = cv2.inRange(hsv, (p["h_lo"], p["s_min"], v_min),
                             (p["h_hi"], 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        out = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a < p["min_area"] or a > p["max_area"]:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if r <= 0:
                continue
            fill = a / (math.pi * r * r)
            if fill < p["min_fill"]:
                continue
            peri = cv2.arcLength(c, True)
            circ = 4 * math.pi * a / (peri * peri) if peri > 0 else 0.0
            if circ < p["min_circ"]:
                continue
            if v_margin is not None:
                cm = np.zeros(V.shape, np.uint8)
                cv2.drawContours(cm, [c], -1, 255, -1)
                v_mean = float(cv2.mean(V, mask=cm)[0])
                if v_mean < bg + v_margin:
                    continue
            else:
                v_mean = float("nan")
            # equivalent-area diameter is steadier than minEnclosingCircle,
            # which one bright speckle can inflate
            d_eq = 2.0 * math.sqrt(a / math.pi)
            out.append(dict(cx=x + offset[0], cy=y + offset[1], d=d_eq,
                            area=a, fill=fill, circ=circ, v=v_mean))
        return out
