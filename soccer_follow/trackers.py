"""Live trackers. Both expose the same two calls: seed(frame, xy) and update(frame).

update() returns (cx, cy, diameter) or None.
"""
import math
import cv2, numpy as np
import config


from detector import BallDetector


class ColorTracker(BallDetector):
    """The measured HSV detector from detector.py, under the tracker interface.

    Kept as a subclass rather than a copy so there is exactly one place where
    the ball's appearance is defined. Tune it in config.BALL_HSV and both the
    offline replay and the live loop change together -- which is the whole
    premise of this project: the gains you tune by watching an overlay video
    are the gains that fly.
    """
    name = "color"


class Sam2Tracker:
    """SAM 2.1 image predictor, prompted each frame with the previous box.

    This is the live-capable way to use SAM 2: rather than propagating a memory
    bank (which drifts and cannot re-acquire), it re-segments every frame from
    a box the previous frame produced. Costs ~70 ms/frame for tiny on MPS, so
    it runs at roughly 10 Hz - which is all the airframe can use anyway.
    """
    name = "sam2"

    def __init__(self, checkpoint="checkpoints/sam2.1_hiera_tiny.pt",
                 model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml",
                 infer_w=640, **kw):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.pred = SAM2ImagePredictor(
            build_sam2(model_cfg, checkpoint, device=self.dev))
        self.infer_w = infer_w
        self.box = None
        self.miss = 0

    def seed(self, frame, xy):
        s = self.infer_w / frame.shape[1]
        x, y = xy[0]*s, xy[1]*s
        r = 22.0
        self.box = np.array([x-r, y-r, x+r, y+r], np.float32)
        self.miss = 0

    def update(self, frame):
        if self.box is None:
            return None
        s = self.infer_w / frame.shape[1]
        small = cv2.resize(frame, (self.infer_w, int(frame.shape[0]*s)))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        # widen the search box a little each time we miss, so a brief occlusion
        # does not permanently lose the object
        pad = 12.0 + 14.0*self.miss
        b = self.box + np.array([-pad, -pad, pad, pad], np.float32)
        b[0::2] = np.clip(b[0::2], 0, small.shape[1]-1)
        b[1::2] = np.clip(b[1::2], 0, small.shape[0]-1)

        with self.torch.inference_mode():
            self.pred.set_image(rgb)
            masks, scores, _ = self.pred.predict(box=b[None, :],
                                                 multimask_output=False)
        mask = masks[0].astype(bool)
        if mask.ndim == 3:
            mask = mask[0]
        got = _blob(mask)

        # reject nonsense: a mask that fills the search box is the box, not a ball
        if got:
            area_frac = mask.sum() / max(1.0, (b[2]-b[0])*(b[3]-b[1]))
            if area_frac > 0.72 or got[2] < 4 or got[2] > 160:
                got = None

        if got:
            cx, cy, d = got
            r = max(8.0, d*0.9)
            self.box = np.array([cx-r, cy-r, cx+r, cy+r], np.float32)
            self.miss = 0
            return (cx/s, cy/s, d/s)
        self.miss = min(self.miss + 1, 6)
        return None


def make(name, **kw):
    if name == "dual":
        from yolo_detector import DualDetector
        return DualDetector(**kw)
    if name == "ballyolo":
        # The fine-tuned single-class detector. See config.BALL_MODEL for the
        # measurements that chose it over COCO.
        from yolo_detector import YoloDetector
        m = dict(config.BALL_MODEL)
        w = m.pop("weights")
        m.update(kw)                      # CLI overrides win
        return YoloDetector(weights=w, classes=None, **m)
    if name == "yolo":
        from yolo_detector import YoloDetector
        return YoloDetector(**kw)
    if name == "hybrid":
        from yolo_detector import HybridDetector
        return HybridDetector(**kw)
    return {"color": ColorTracker, "sam2": Sam2Tracker}[name](**kw)
