"""
Offline analysis of a real drone clip.

Runs a yellow-ball detector over every frame, then pushes the detections
through the SAME controller that flies the drone (controller.py), so the
numbers here are the numbers the aircraft would have seen.

Usage:
    python3 analyze_clip.py clips/foo.MP4 --shot side --out logs/foo
Outputs:
    <out>_track.csv    per-frame detection + command
    <out>_summary.json aggregate stats
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from detector import BallDetector


# ---------- main --------------------------------------------------------

def _infer_ms(det, frames):
    """Average model time per frame. The hybrid keeps its model one level
    down, on .yolo -- the first version looked for .t_infer on the top object,
    found nothing, and reported null, which reads as 'free' rather than
    'not measured'."""
    t = getattr(det, "t_infer", None)
    if t is None:
        t = getattr(getattr(det, "yolo", None), "t_infer", None)
    return None if t is None else round(1000 * t / max(1, frames), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--shot", default="side")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--detector", choices=["color", "yolo", "hybrid"],
                    default="color")
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()

    import config
    from controller import Controller

    cap = cv2.VideoCapture(args.clip)
    if not cap.isOpened():
        raise SystemExit("cannot open %s" % args.clip)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if args.detector == "color":
        det = BallDetector()
    elif args.detector == "yolo":
        from yolo_detector import YoloDetector
        det = YoloDetector(weights=args.weights)
        print(f"yolo on {det.device}, weights {args.weights}")
    else:
        from yolo_detector import HybridDetector
        det = HybridDetector(weights=args.weights)
        print(f"hybrid: colour every frame, yolo every {det.check_every} on "
              f"{det.yolo.device}")
    ctl = Controller(shot=args.shot, width=W, height=H,
                     d_scale=getattr(det, "d_scale", None))

    out = args.out or os.path.splitext(args.clip)[0]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    f = open(out + "_track.csv", "w")
    f.write("frame,t,found,cx,cy,d,mode,range_m,state,ex,ey,yaw_rate,v_fwd,v_lat,v_vert\n")

    # Write the overlay through ffmpeg rather than cv2.VideoWriter. OpenCV
    # silently falls back to mpeg4 when it has no h264 encoder, which turned a
    # 115 s clip into a 286 MB file. Piping raw frames to ffmpeg is both
    # smaller and honest about failing.
    vw = None
    if args.overlay:
        vw = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", "%dx%d" % (W, H), "-r", "%.3f" % fps, "-i", "-",
             "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", args.overlay],
            stdin=subprocess.PIPE)

    i = 0; found = 0
    diam = []; rng = []; gaps = []; gap = 0
    cmds = []
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        b = det.detect(frame)
        if b:
            found += 1
            diam.append(b['d'])
            if gap:
                gaps.append(gap); gap = 0
            r = ctl.step(t, b['cx'], b['cy'], b['d'])
        else:
            gap += 1
            r = ctl.step(t, None, None, None)
        rm = r.get('range_m')
        if rm is not None and not math.isnan(rm):
            rng.append(rm)
        cmds.append((r.get('yaw_rate', 0), r.get('v_forward', 0),
                     r.get('v_lateral', 0), r.get('v_vertical', 0)))
        f.write("%d,%.3f,%d,%s,%s,%s,%s,%s,%s,%s,%s,%.4f,%.3f,%.3f,%.3f\n" % (
            i, t, 1 if b else 0,
            ("%.1f" % b['cx']) if b else "", ("%.1f" % b['cy']) if b else "",
            ("%.1f" % b['d']) if b else "", b['mode'] if b else "",
            ("%.2f" % r['range_m']) if r.get('range_m') else "",
            r.get('state', ''),
            ("%.4f" % r['ex']) if r.get('ex') is not None else "",
            ("%.4f" % r['ey']) if r.get('ey') is not None else "",
            r.get('yaw_rate', 0), r.get('v_forward', 0),
            r.get('v_lateral', 0), r.get('v_vertical', 0)))
        if vw is not None:
            if b:
                cv2.circle(frame, (int(b['cx']), int(b['cy'])), int(b['d'] / 2) + 6,
                           (0, 255, 255), 2)
            cv2.putText(frame, "%s r=%s" % (r.get('state', ''),
                        ("%.1fm" % r['range_m']) if r.get('range_m') else "-"),
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            vw.stdin.write(frame.tobytes())
        i += 1
        if args.max_frames and i >= args.max_frames:
            break
    cap.release()
    f.close()
    if vw is not None:
        vw.stdin.close(); vw.wait()
    if gap:
        gaps.append(gap)

    def pct(a, p):
        return float(np.percentile(a, p)) if len(a) else None

    # Flicker: how often the lock breaks, and for how long. A detector that
    # misses 8% of frames in two long dropouts is usable; one that misses the
    # same 8% as 200 single-frame gaps is not, because every one of those is a
    # command discontinuity. The headline detect_rate hides the difference,
    # which is why "it flickers" and "92% detection" were both true at once.
    short = [g for g in gaps if g <= 3]
    mins = max(1e-6, i / fps / 60.0)
    s = dict(
        clip=os.path.basename(args.clip), shot=args.shot,
        detector=args.detector,
        breaks_per_min=round(len(gaps) / mins, 1),
        short_gaps=len(short),
        short_gap_frac=round(len(short) / max(1, len(gaps)), 3),
        infer_ms=_infer_ms(det, i),
        yolo_vetoes=getattr(det, "vetoes", None),
        width=W, height=H, fps=round(fps, 2), frames=i,
        wall_s=round(time.time() - t0, 1),
        proc_fps=round(i / max(1e-6, time.time() - t0), 1),
        detected=found, detect_rate=round(found / max(1, i), 4),
        gaps_n=len(gaps),
        gap_frames_max=max(gaps) if gaps else 0,
        gap_frames_p90=pct(gaps, 90),
        gap_ms_max=round(1000 * (max(gaps) if gaps else 0) / fps, 1),
        diam_px=dict(p5=pct(diam, 5), p50=pct(diam, 50), p95=pct(diam, 95)),
        range_m=dict(p5=pct(rng, 5), p50=pct(rng, 50), p95=pct(rng, 95)),
        cmd_abs_p95=dict(
            yaw=pct([abs(c[0]) for c in cmds], 95),
            fwd=pct([abs(c[1]) for c in cmds], 95),
            lat=pct([abs(c[2]) for c in cmds], 95),
            vert=pct([abs(c[3]) for c in cmds], 95)),
        focal_px=round(config.focal_px(W), 1),
    )
    with open(out + "_summary.json", "w") as g:
        json.dump(s, g, indent=2)
    print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
