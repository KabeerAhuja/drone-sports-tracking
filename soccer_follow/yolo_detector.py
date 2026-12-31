"""YOLO ball detector, same interface as detector.BallDetector.

Why this exists: the colour detector answers "where is the brightest
yellow round thing", which is a question dry grass can also answer. YOLO
answers "where are the sports balls", which grass cannot. That is the whole
difference, and it is why the flicker and the occasional wrong lock are not
threshold-tuning problems.

    pip install ultralytics

The weights download themselves on first run (needs internet ONCE -- do it at
home, not at the field). COCO class 32 is "sports ball".

THE PROBLEM WITH YOLO HERE, stated plainly: your ball is about 17 px across in
a 1280-wide frame. YOLO's default 640 input halves that to ~8 px, which is at
or past the edge of what a COCO-trained model reliably finds. Running the
whole frame at 1280 fixes the resolution and costs the frame rate.

So this does what tracking pipelines actually do: once it has a lock, it runs
the model on a small CROP around where the ball should be, upscaled. The ball
then fills a useful fraction of the input instead of a handful of pixels, and
the crop is cheap because it is small. A full-frame pass only happens when
there is no lock, or periodically to re-check.

    det = YoloDetector()
    det.update(frame)   # -> (cx, cy, diameter) or None
"""
import math
import os
import time

# torchvision's NMS has no MPS kernel, so ultralytics dies on Apple Silicon
# the moment it post-processes a detection. This makes torch fall back to CPU
# for that one op. It MUST be set before torch is imported anywhere, which is
# why it sits at module scope and not inside a function.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np

import config

SPORTS_BALL = 32          # COCO


def _pick_device(pref=None):
    if pref:
        return pref
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class YoloDetector:
    """Returns dict(cx, cy, d, conf, mode) or None.

    d is a REAL ball diameter from the box, not a thresholded blob, so no
    D_SCALE correction applies.
    """
    name = "yolo"
    # MEASURED, 2026-09-06, on 38 frames of flight 3: the half-max diameter of
    # the ball is 0.75x the box YOLO reports. COCO boxes are trained to enclose
    # the object generously, and on an 11-20 px target that padding is a third
    # of the width. Assuming 1.0 put every range estimate 33% short.
    #
    # Check: flight 3 median box 13.6 px. At 1.00 that reads 13.6 m; geometry
    # (8.8 m altitude, 35 deg depression) said 16.5 m. At 0.75 it reads 18.2 m
    # -- within 10% of geometry, from two completely independent measurements.
    d_scale = 0.75

    def __init__(self, weights="yolov8n.pt", conf=0.20, conf_roi=0.12,
                 imgsz_full=960, imgsz_roi=320, roi_scale=7.0,
                 device=None, classes=(SPORTS_BALL,), max_miss=15,
                 full_every=30, d_scale=None):
        from ultralytics import YOLO           # imported late: optional dep
        self.device = _pick_device(device)
        self.model = YOLO(weights)
        # A single-class ball model has no class filter to apply, and its
        # boxes are a different size from COCO's, so d_scale is per-weights.
        if d_scale is not None:
            self.d_scale = float(d_scale)
        self.conf, self.conf_roi = conf, conf_roi
        self.imgsz_full, self.imgsz_roi = imgsz_full, imgsz_roi
        self.roi_scale = roi_scale
        self.classes = None if classes is None else list(classes)
        self.max_miss = max_miss
        self.full_every = full_every           # forced full pass every N frames
        self.last = None                       # (cx, cy, d)
        self.misses = 0
        self.frames = 0
        self.t_infer = 0.0

    # -- interface parity with detector.BallDetector ---------------------
    def reset(self):
        self.last = None
        self.misses = 0

    def seed(self, frame, xy=None):
        if xy:
            self.last = (float(xy[0]), float(xy[1]), 20.0)
            self.misses = 0

    def update(self, frame):
        b = self.detect(frame)
        return (b["cx"], b["cy"], b["d"]) if b else None

    # -- internals -------------------------------------------------------
    def _infer(self, img, imgsz, conf):
        t0 = time.perf_counter()
        kw = dict(imgsz=imgsz, conf=conf, device=self.device, verbose=False)
        if self.classes is not None:      # None = the weights have one class
            kw["classes"] = self.classes
        r = self.model.predict(img, **kw)[0]
        self.t_infer += time.perf_counter() - t0
        out = []
        if r.boxes is None:
            return out
        for box in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            w, h = x2 - x1, y2 - y1
            if w <= 1 or h <= 1:
                continue
            # a ball's box is square; a very oblong one is something else
            ar = max(w, h) / max(1e-6, min(w, h))
            if ar > 2.2:
                continue
            out.append(dict(cx=(x1 + x2) / 2.0, cy=(y1 + y2) / 2.0,
                            d=(w + h) / 2.0, conf=float(box.conf[0]), ar=ar))
        return out

    def detect(self, bgr):
        H, W = bgr.shape[:2]
        self.frames += 1
        force_full = (self.frames % self.full_every == 0)

        if self.last is not None and self.misses < self.max_miss and not force_full:
            cx, cy, d = self.last
            half = max(80.0, self.roi_scale * d)
            x0 = int(max(0, cx - half)); x1 = int(min(W, cx + half))
            y0 = int(max(0, cy - half)); y1 = int(min(H, cy + half))
            crop = bgr[y0:y1, x0:x1]
            if crop.size:
                # The crop is upscaled to imgsz_roi by the model's own
                # letterbox, so a 17 px ball inside a 240 px crop arrives as
                # ~24 px at 320 -- a size COCO weights actually handle.
                cands = self._infer(crop, self.imgsz_roi, self.conf_roi)
                for c in cands:
                    c["cx"] += x0
                    c["cy"] += y0
                if cands:
                    best = min(cands, key=lambda c: (c["cx"] - cx) ** 2
                                                  + (c["cy"] - cy) ** 2)
                    jump = math.hypot(best["cx"] - cx, best["cy"] - cy)
                    if jump <= 6.0 * max(d, 8.0):
                        self.last = (best["cx"], best["cy"],
                                     0.8 * d + 0.2 * best["d"])
                        self.misses = 0
                        best["mode"] = "roi"
                        return best

        cands = self._infer(bgr, self.imgsz_full, self.conf)
        if cands:
            if self.last is not None:
                cx, cy, _ = self.last
                best = max(cands, key=lambda c: c["conf"]
                           - 0.0002 * math.hypot(c["cx"] - cx, c["cy"] - cy))
            else:
                best = max(cands, key=lambda c: c["conf"])
            self.last = (best["cx"], best["cy"], best["d"])
            self.misses = 0
            best["mode"] = "full"
            return best

        self.misses += 1
        return None


class HybridDetector:
    """Colour detector for position, YOLO as an occasional referee.

    The colour detector runs at ~220 fps and is right most of the time; YOLO
    is slower and much harder to fool. So: take the colour detection every
    frame, and every `check_every` frames ask YOLO whether the thing being
    tracked is actually a ball. If YOLO disagrees twice in a row, drop the
    lock and let the colour detector re-acquire somewhere else.

    Cheaper than running YOLO on every frame, and it fixes the failure the
    colour detector actually has -- confidently holding onto a patch of grass.
    """
    name = "hybrid"

    def __init__(self, check_every=10, **kw):
        from detector import BallDetector
        self.colour = BallDetector()
        self.yolo = YoloDetector(**kw)
        self.t_infer = 0.0
        self.d_scale = self.colour.d_scale
        self.check_every = check_every
        self.n = 0
        self.disagreements = 0
        self.vetoes = 0

    def reset(self):
        self.colour.reset(); self.yolo.reset()

    def seed(self, frame, xy=None):
        self.colour.seed(frame, xy); self.yolo.seed(frame, xy)

    def update(self, frame):
        b = self.detect(frame)
        return (b["cx"], b["cy"], b["d"]) if b else None

    def detect(self, bgr):
        self.n += 1
        b = self.colour.detect(bgr)
        if b is None:
            return None
        if self.n % self.check_every:
            return b

        self.yolo.last = (b["cx"], b["cy"], max(b["d"], 12.0))
        self.yolo.misses = 0
        v = self.yolo.detect(bgr)
        agrees = v is not None and math.hypot(v["cx"] - b["cx"],
                                              v["cy"] - b["cy"]) < 4.0 * b["d"]
        if agrees:
            self.disagreements = 0
            return b
        self.disagreements += 1
        if self.disagreements >= 2:
            # two strikes: whatever we are holding, it is not a ball
            self.colour.reset()
            self.disagreements = 0
            self.vetoes += 1
            return None
        return b


class DualDetector:
    """Two independent detectors, either of which may see the ball.

    WHY THIS EXISTS -- MEASURED, 2026-09-06.

    Flight 153457 sat in HOLD for fifteen seconds with the ball plainly in
    frame, near centre, because the fine-tuned ball model returned nothing.
    Run on those exact frames offline:

        frame 605   ball: nothing at any imgsz/conf     coco: 0.038
        frame 700   ball: nothing                       coco: 0.291
        frame 920   ball: nothing                       coco: 0.756

    And on flight 133543 the ranking is the other way round -- the ball model
    recovered 27.5% of the frames COCO was blind on. Across the bench, ball
    scored 50% on 133543 and 0% on 133325. Neither model is better. They fail
    on DIFFERENT scenes, which is the one situation where running both is
    worth its cost.

    Cost: about 14 ms each on MPS, so ~30 Hz instead of ~43. The control loop
    runs at 20 Hz. There is nothing to spend the headroom on.

    Arbitration, in order:
      - both hit and agree (within `agree_px`): take the more confident.
      - both hit and disagree: take whichever is nearer the last known
        position. A detector that has just jumped across the frame is the one
        that is wrong.
      - one hits: take it.
      - neither: report a miss.
    """
    name = "dual"

    def __init__(self, agree_px=90.0, **kw):
        cb = dict(config.BALL_MODEL)
        wb = cb.pop("weights")
        cb.update(kw)
        self.ball = YoloDetector(weights=wb, classes=None, **cb)
        # COCO stays on its own measured settings; they are not the ball
        # model's and never were.
        self.coco = YoloDetector(weights="yolov8n.pt", conf=0.08, conf_roi=0.05,
                                 imgsz_full=960, imgsz_roi=320)
        self.agree_px = float(agree_px)
        self.last = None
        self.t_infer = 0.0
        self.d_scale = 1.0        # each sub-detector scales its own diameter
        self.n = dict(ball=0, coco=0, both=0, miss=0)

    def reset(self):
        self.ball.reset(); self.coco.reset(); self.last = None

    def seed(self, frame, xy=None):
        self.ball.seed(frame, xy); self.coco.seed(frame, xy)

    def update(self, frame):
        b = self.detect(frame)
        return (b["cx"], b["cy"], b["d"]) if b else None

    def _scaled(self, det, src):
        if det is None:
            return None
        out = dict(det)
        out["d"] = det["d"] * src.d_scale     # to a real ball diameter
        out["src"] = src.name
        return out

    def detect(self, bgr):
        db = self._scaled(self.ball.detect(bgr), self.ball)
        dc = self._scaled(self.coco.detect(bgr), self.coco)
        self.t_infer = self.ball.t_infer + self.coco.t_infer

        if db and dc:
            gap = math.hypot(db["cx"] - dc["cx"], db["cy"] - dc["cy"])
            if gap <= self.agree_px:
                pick = db if db["conf"] >= dc["conf"] else dc
                self.n["both"] += 1
            elif self.last is not None:
                lx, ly = self.last
                pick = min((db, dc), key=lambda d: math.hypot(d["cx"] - lx,
                                                              d["cy"] - ly))
                self.n["both"] += 1
            else:
                pick = db if db["conf"] >= dc["conf"] else dc
                self.n["both"] += 1
        elif db:
            pick = db; self.n["ball"] += 1
        elif dc:
            pick = dc; self.n["coco"] += 1
        else:
            self.n["miss"] += 1
            return None

        self.last = (pick["cx"], pick["cy"])
        # Both sub-detectors keep their own ROI state. Hand the winner to the
        # loser so the one that went blind is looking in the right place on
        # the next frame instead of hunting the whole picture.
        for sub, mine in ((self.ball, db), (self.coco, dc)):
            if mine is None:
                sub.last = (pick["cx"], pick["cy"],
                            pick["d"] / max(1e-6, sub.d_scale))
                sub.misses = 0
        return pick

    def report(self):
        t = sum(self.n.values()) or 1
        return ("detections: both %d (%.0f%%)  ball only %d (%.0f%%)  "
                "coco only %d (%.0f%%)  neither %d (%.0f%%)"
                % (self.n["both"], 100*self.n["both"]/t,
                   self.n["ball"], 100*self.n["ball"]/t,
                   self.n["coco"], 100*self.n["coco"]/t,
                   self.n["miss"], 100*self.n["miss"]/t))
