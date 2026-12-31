#!/usr/bin/env python3
"""Video in -> tracks.csv out.

Two methods:
  --method color   fast, no deps beyond opencv. The HSV detector measured
                   from the 2026-09-05 clips: 92%% on your own footage at
                   ~220 fps. This is the default now.
  --method sam2    SAM 2.1 tiny. Click the ball on frame 1, it propagates.

Output columns: frame,t,cx,cy,diameter,ok
  cx,cy      ball centre in pixels, in PROC_W x PROC_H coordinates
  diameter   equivalent diameter, 2*sqrt(area/pi), in pixels
  ok         1 if the ball was found this frame, 0 if not
"""
import argparse, csv, math, os, sys, tempfile, shutil
import cv2, numpy as np
import config, vidio
from detector import BallDetector


# --------------------------------------------------------------- helpers
def open_clip(path):
    cap, fps, _real = vidio.open_clip(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, n


def mask_to_measurement(mask):
    """Largest blob in a boolean mask -> (cx, cy, equivalent diameter)."""
    m = (mask.astype(np.uint8)) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 6:
        return None
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    return cx, cy, 2.0 * math.sqrt(area / math.pi)


def pick_point(frame):
    """Click the ball. Returns (x, y) in frame coordinates."""
    disp = frame.copy()
    scale = 1280.0 / disp.shape[1]
    disp = cv2.resize(disp, None, fx=scale, fy=scale)
    pt = {}

    def on_click(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pt["xy"] = (x / scale, y / scale)

    win = "click the ball, then press any key"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)
    while True:
        show = disp.copy()
        if "xy" in pt:
            cv2.circle(show, (int(pt["xy"][0]*scale), int(pt["xy"][1]*scale)),
                       9, (0, 0, 255), 2)
        cv2.imshow(win, show)
        k = cv2.waitKey(30)
        if k != -1 and "xy" in pt:
            break
        if k == 27:
            cv2.destroyAllWindows(); sys.exit("cancelled")
    cv2.destroyAllWindows()
    return pt["xy"]


# --------------------------------------------------------------- color method
def track_color(path, args):
    """The measured detector from detector.py, one frame at a time.

    Deliberately not a second implementation. There is exactly one place that
    knows what the ball looks like (config.BALL_HSV -> detector.BallDetector)
    and both this offline pass and the live loop go through it, so tuning the
    thresholds on a clip tunes the thing that flies.

    Note it runs at NATIVE resolution, not resized to config.PROC_W. Resizing
    up from a 720p link invents pixels and inflates the measured diameter,
    which lands straight in the range estimate.
    """
    cap, fps, n = open_clip(path)
    det = BallDetector()
    rows, i = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        got = det.update(frame)
        rows.append([i, round(i / fps, 4),
                     round(got[0], 2) if got else 0.0,
                     round(got[1], 2) if got else 0.0,
                     round(got[2], 2) if got else 0.0,
                     1 if got else 0])
        i += 1
        if args.limit and i >= args.limit:
            break
    cap.release()
    return rows, fps


# --------------------------------------------------------------- sam2 method
def track_sam2(path, args):
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "cpu":
        print("!! MPS unavailable, running on CPU. This will be very slow.")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
        print("!! PYTORCH_ENABLE_MPS_FALLBACK is not set to 1 - expect a crash.")

    cap, fps, n = open_clip(path)
    tmp = tempfile.mkdtemp(prefix="bf_frames_")
    print(f"extracting frames to {tmp} ...")
    sizes, i = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (config.PROC_W, config.PROC_H))
        # SAM 2 wants a directory of jpgs; downscale so memory stays sane
        small = cv2.resize(frame, (args.infer_w,
                                   int(args.infer_w * config.PROC_H / config.PROC_W)))
        cv2.imwrite(os.path.join(tmp, f"{i:06d}.jpg"), small,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        if i == 0:
            first_full, first_small = frame.copy(), small.copy()
            sizes = [small.shape[1], small.shape[0]]
        i += 1
        if args.limit and i >= args.limit:
            break
    cap.release()
    nframes = i
    print(f"{nframes} frames at {sizes[0]}x{sizes[1]} for inference")

    if args.point:
        px, py = [float(v) for v in args.point.split(",")]
    else:
        px, py = pick_point(first_full)
    sx = sizes[0] / config.PROC_W
    print(f"seed point: ({px:.0f}, {py:.0f}) in full res")

    predictor = build_sam2_video_predictor(args.model_cfg, args.checkpoint,
                                           device=dev)
    state = predictor.init_state(video_path=tmp)
    predictor.reset_state(state)
    predictor.add_new_points_or_box(
        inference_state=state, frame_idx=0, obj_id=1,
        points=np.array([[px * sx, py * sx]], np.float32),
        labels=np.array([1], np.int32))

    rows = [None] * nframes
    for idx, obj_ids, logits in predictor.propagate_in_video(state):
        mask = (logits[0] > 0.0).squeeze().cpu().numpy()
        meas = mask_to_measurement(mask)
        t = idx / fps
        if meas:
            rows[idx] = [idx, round(t, 4), round(meas[0] / sx, 2),
                         round(meas[1] / sx, 2), round(meas[2] / sx, 2), 1]
        else:
            rows[idx] = [idx, round(t, 4), 0.0, 0.0, 0.0, 0]
        if idx % 30 == 0:
            print(f"  frame {idx}/{nframes}", end="\r", flush=True)

    shutil.rmtree(tmp, ignore_errors=True)
    return [r for r in rows if r is not None], fps


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--out", default=None)
    ap.add_argument("--method", choices=["color", "sam2"], default="color")
    ap.add_argument("--point", default=None, help="seed as 'x,y' to skip the click")
    ap.add_argument("--limit", type=int, default=0, help="stop after N frames")
    ap.add_argument("--infer-w", type=int, default=1024)
    ap.add_argument("--checkpoint", default="checkpoints/sam2.1_hiera_tiny.pt")
    ap.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    a = ap.parse_args()

    out = a.out or os.path.splitext(a.clip)[0] + "_tracks.csv"
    rows, fps = (track_color if a.method == "color" else track_sam2)(a.clip, a)

    # width of the frames we actually measured in - the pixel-to-metre
    # conversion depends on it
    _c = cv2.VideoCapture(a.clip)
    src_w = int(_c.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.PROC_W
    _c.release()

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "cx", "cy", "diameter", "ok"])
        w.writerows(rows)

    hits = sum(r[5] for r in rows)
    dias = [r[4] for r in rows if r[5]]
    print(f"\nwrote {out}")
    print(f"  {hits}/{len(rows)} frames tracked  ({100*hits/max(1,len(rows)):.1f}%)")
    if dias:
        print(f"  ball diameter: median {np.median(dias):.1f} px "
              f"-> ~{config.range_from_diameter(float(np.median(dias)), src_w):.1f} m "
              f"slant range  (at {src_w} px wide)")
    lost = len(rows) - hits
    if lost:
        print(f"  lost on {lost} frames ({lost/fps:.1f} s of the clip)")

if __name__ == "__main__":
    main()
