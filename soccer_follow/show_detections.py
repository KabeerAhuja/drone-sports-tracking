"""Draw a detector's raw output over a recorded flight so you can WATCH it.

The bench prints numbers. Numbers can be argued with. This renders what the
model actually saw, frame by frame, so the argument ends.

    python3 show_detections.py                      # newest flight, ball model
    python3 show_detections.py --weights yolov8n.pt --coco --conf 0.08
    python3 show_detections.py --stamp 20260906_172732

Output: logs/detections_<stamp>_<tag>.mp4, plus a handful of still frames as
jpgs next to it.

What is drawn:
  orange boxes   EVERY detection the model returned, with its confidence and
                 box diameter. Not the one a tracker would have picked -- all
                 of them. This is the honest picture.
  green cross    where the LIVE flight's detector said the ball was on this
                 frame, straight out of live_<stamp>.csv. Ground truth as far
                 as we have any.
  green circle   the live detector's ball diameter, to scale.
"""
import argparse
import csv
import glob
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2

ORANGE = (30, 160, 240)
GREEN = (90, 210, 120)
GREY = (205, 212, 205)
RED = (60, 60, 235)


def pick_device(pref=None):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--stamp", default=None,
                    help="flight stamp, e.g. 20260906_172732; default newest")
    ap.add_argument("--weights", default="ball_yolov8n_soccer.pt")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--coco", action="store_true",
                    help="restrict to COCO class 32 (use with yolov8n.pt)")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stills", type=int, default=8,
                    help="how many still jpgs to drop out along the way")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    if a.stamp:
        mp4 = os.path.join(a.logdir, "rec_%s_raw.mp4" % a.stamp)
    else:
        cands = sorted(glob.glob(os.path.join(a.logdir, "rec_*_raw.mp4")))
        if not cands:
            sys.exit("no recordings in %s" % a.logdir)
        mp4 = cands[-1]
        a.stamp = os.path.basename(mp4)[4:19]
    if not os.path.exists(mp4):
        sys.exit("no such recording: %s" % mp4)
    cpath = os.path.join(a.logdir, "live_%s.csv" % a.stamp)
    rows = list(csv.DictReader(open(cpath))) if os.path.exists(cpath) else []

    tag = a.tag or (os.path.splitext(os.path.basename(a.weights))[0]
                    + "_%d_c%02d" % (a.imgsz, int(a.conf * 100)))
    out = os.path.join(a.logdir, "detections_%s_%s.mp4" % (a.stamp, tag))

    from ultralytics import YOLO
    device = pick_device(a.device)
    model = YOLO(a.weights)
    print("flight %s   weights %s   imgsz %d   conf %.2f   device %s"
          % (a.stamp, a.weights, a.imgsz, a.conf, device))

    cap = cv2.VideoCapture(mp4)
    if not cap.isOpened():
        sys.exit("cannot open %s" % mp4)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))

    kw = dict(imgsz=a.imgsz, conf=a.conf, device=device, verbose=False)
    if a.coco:
        kw["classes"] = [32]

    idx = n = 0
    n_boxes = 0
    stills_at = set()
    t0 = time.time()
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if a.stills:
        step = max(1, total // (a.stills * max(1, a.stride)))
        stills_at = set(range(0, total, step * max(1, a.stride)))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % a.stride:
            idx += 1
            continue
        vis = frame.copy()

        # crosshair, so you can see where centre is
        cv2.line(vis, (W // 2 - 22, H // 2), (W // 2 + 22, H // 2), GREY, 1)
        cv2.line(vis, (W // 2, H // 2 - 22), (W // 2, H // 2 + 22), GREY, 1)

        r = model.predict(frame, **kw)[0]
        boxes = list(r.boxes or [])
        n_boxes += len(boxes)
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            d = ((x2 - x1) + (y2 - y1)) / 2.0
            cv2.rectangle(vis, (x1, y1), (x2, y2), ORANGE, 2)
            cv2.putText(vis, "%.2f  d%.0f" % (float(b.conf[0]), d),
                        (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, ORANGE, 1, cv2.LINE_AA)

        live = None
        if idx < len(rows):
            rr = rows[idx]
            if rr.get("seen") in ("1", "True", "true") and rr.get("cx"):
                live = (float(rr["cx"]), float(rr["cy"]),
                        float(rr.get("diameter") or 20))
        if live:
            x, y, d = int(live[0]), int(live[1]), max(6, int(live[2]))
            cv2.circle(vis, (x, y), d, GREEN, 2)
            cv2.line(vis, (x - 16, y), (x + 16, y), GREEN, 1)
            cv2.line(vis, (x, y - 16), (x, y + 16), GREEN, 1)
            cv2.putText(vis, "live  d%d" % d, (x + d + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1, cv2.LINE_AA)

        head = ("%s   frame %d   %s @%d conf%.2f   %d box%s"
                % (a.stamp, idx, os.path.basename(a.weights), a.imgsz,
                   a.conf, len(boxes), "" if len(boxes) == 1 else "es"))
        cv2.rectangle(vis, (0, 0), (W, 30), (25, 25, 25), -1)
        cv2.putText(vis, head, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(vis, "orange = model   green = what the flight tracked",
                    (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (235, 235, 235), 1, cv2.LINE_AA)
        if live is None:
            cv2.putText(vis, "flight had NO lock", (W - 250, H - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)

        vw.write(vis)
        if idx in stills_at:
            cv2.imwrite(os.path.join(
                a.logdir, "detections_%s_%s_f%05d.jpg" % (a.stamp, tag, idx)),
                vis)
        n += 1
        idx += 1
        if a.max_frames and n >= a.max_frames:
            break
    cap.release()
    vw.release()

    print("%d frames, %d boxes total (%.2f per frame) in %.0fs"
          % (n, n_boxes, n_boxes / max(1, n), time.time() - t0))
    print("wrote %s" % out)
    if a.stills:
        print("stills: %s" % os.path.join(
            a.logdir, "detections_%s_%s_f*.jpg" % (a.stamp, tag)))


if __name__ == "__main__":
    main()
