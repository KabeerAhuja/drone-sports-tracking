"""
live_pnp.py — LIVE homography overlay from the drone feed, using the NEW PnP pipeline:
  foul-pose + rubber + infield 50ft-circle (+ foul/arc corners) -> metric homography.
  Parallel model inference @960, framing gate, feet-only HUD, records mp4 + CSV + log,
  auto-reconnects on feed dropouts.

  python drone_video/live_pnp.py            # watch the homography solve live
  python drone_video/live_pnp.py --track    # + plot people positions in feet
  options: [--crop x0 y0 x1 y1] [--fps 10] [--out FILE]
Press 'q' to stop; recording + CSV finalized on exit.

Field OUTPUT convention: HOME=(0,0), +y toward mound/CF, +x toward 3rd base.
(The solver uses +x toward 1B internally; person output negates x.)
"""
import os, sys, time, glob, subprocess, argparse, csv, traceback
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "labeling"))

import cv2, numpy as np, torch
from ultralytics import YOLO
import infield_pnp as PNP               # detect_parallel, icp_infield, draw helpers, D, R_INF, IMGSZ, FOUL/RUB/INF

PERSON_MODEL = "yolo11s.pt"
COND_MAX, RESID_MAX = 8e5, 15.0         # reject degenerate / low-oblique solves
FX, FY = 150.0, 260.0                   # mini-map extent (feet)
STALE = 2.0


def on_field(x, y, tol=10.0):
    return (-tol <= y <= 250.0 + tol) and (abs(x) <= y + tol * 1.42)


def draw_field(img, H, det):
    """projected feet grid + recovered 50ft circle + foul lines + arc + corners + home + rubber."""
    home, f1, f3, rL, rR, arc = det
    for Yv in range(0, 81, 10):
        p = [PNP.W2I(H, X, Yv) for X in np.linspace(-70, 70, 141)]
        for a, b in zip(p, p[1:]):
            if abs(a[0]) < 1e4 and abs(b[0]) < 1e4: cv2.line(img, a, b, (70, 150, 170), 1, cv2.LINE_AA)
    for Xv in range(-70, 71, 10):
        p = [PNP.W2I(H, Xv, Yv) for Yv in np.linspace(0, 80, 81)]
        for a, b in zip(p, p[1:]):
            if abs(a[0]) < 1e4 and abs(b[0]) < 1e4: cv2.line(img, a, b, (150, 150, 70), 1, cv2.LINE_AA)
    th = np.linspace(0, 2 * np.pi, 160); pc = [PNP.W2I(H, PNP.R_INF * np.cos(t), PNP.D + PNP.R_INF * np.sin(t)) for t in th]
    for a, b in zip(pc, pc[1:]):
        if abs(a[0]) < 1e4 and abs(b[0]) < 1e4: cv2.line(img, a, b, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(home)), tuple(np.int32(f1)), (255, 0, 255), 3)
    cv2.line(img, tuple(np.int32(home)), tuple(np.int32(f3)), (255, 255, 0), 3)
    for a in arc: cv2.circle(img, tuple(np.int32(a)), 3, (0, 255, 255), -1)
    for ii, c in ((PNP.foul_arc_intersection(home, f1 - home, arc), (255, 0, 255)),
                  (PNP.foul_arc_intersection(home, f3 - home, arc), (255, 255, 0))):
        cv2.circle(img, tuple(np.int32(ii)), 10, c, -1); cv2.circle(img, tuple(np.int32(ii)), 13, (255, 255, 255), 2)
    cv2.circle(img, tuple(np.int32(home)), 8, (0, 0, 255), -1)
    for r in (rL, rR): cv2.circle(img, tuple(np.int32(r)), 6, (0, 230, 0), -1)


def hud(img, fps, framing_ok, reproj, npersons):
    lines = [f"{fps:4.1f} fps   imgsz {PNP.IMGSZ}" + (f"   persons {npersons}" if npersons is not None else ""),
             (f"reproj rubber {reproj:.1f} ft" if reproj is not None else "homography  --")]
    cv2.rectangle(img, (0, 0), (560, 76), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (10, 30 + i * 34), cv2.FONT_HERSHEY_SIMPLEX, .72,
                    (0, 255, 0) if (i == 0 or reproj is not None) else (150, 150, 150), 2)
    c = (40, 170, 40) if framing_ok else (0, 0, 220)
    cv2.rectangle(img, (0, img.shape[0] - 46), (img.shape[1], img.shape[0]), c, -1)
    cv2.putText(img, "FRAMING OK  full dirt circle in view" if framing_ok else
                "FRAMING BAD  climb / tilt down until the whole dirt circle is in frame",
                (12, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, .72, (255, 255, 255), 2)


def process_persons(img, pres, H, t_sec, writer, trail):
    world = []
    Hi = np.linalg.pinv(H)
    if pres.boxes is None:
        return world
    cls = pres.boxes.cls.cpu().numpy(); cf = pres.boxes.conf.cpu().numpy(); xyxy = pres.boxes.xyxy.cpu().numpy()
    for i in range(len(cls)):
        if int(cls[i]) != 0:
            continue
        x1, y1, x2, y2 = xyxy[i]; u = (x1 + x2) / 2.0; v = y2
        q = Hi @ [u, v, 1]; p = q[:2] / q[2]; xw, yw = -float(p[0]), float(p[1])   # +x -> 3B
        if not on_field(xw, yw):
            continue
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
        cv2.circle(img, (int(u), int(v)), 6, (255, 128, 0), -1)
        cv2.putText(img, f"({xw:.0f},{yw:.0f})ft", (int(x1), int(y2) + 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 128, 0), 2)
        world.append((xw, yw)); trail.append((xw, yw))
        if writer is not None:
            writer.writerow([f"{t_sec:.2f}", f"{float(cf[i]):.2f}", f"{u:.1f}", f"{v:.1f}", f"{xw:.2f}", f"{yw:.2f}"])
    return world


def _w2m(x, y, W, Hh, m):
    return (int(np.clip(W / 2 + (x / FX) * (W / 2 - m), 0, W - 1)),
            int(np.clip((Hh - m) - (y / FY) * (Hh - 2 * m), 0, Hh - 1)))


def minimap(world_now, trail, W=240, Hh=300, m=16):
    mm = np.full((Hh, W, 3), 30, np.uint8); cv2.rectangle(mm, (0, 0), (W - 1, Hh - 1), (90, 90, 90), 1)
    for sx in (-1, 1):
        cv2.line(mm, _w2m(0, 0, W, Hh, m), _w2m(sx * FX, FX, W, Hh, m), (120, 120, 120), 1)
    th = np.linspace(0, np.pi, 40); circ = [_w2m(PNP.R_INF * np.cos(t), PNP.D + PNP.R_INF * np.sin(t), W, Hh, m) for t in th]
    for a, b in zip(circ, circ[1:]): cv2.line(mm, a, b, (0, 120, 180), 1)
    cv2.circle(mm, _w2m(0, PNP.D, W, Hh, m), 3, (0, 230, 0), -1)      # rubber
    cv2.circle(mm, _w2m(0, 0, W, Hh, m), 4, (0, 0, 255), -1)         # home
    for j, (x, y) in enumerate(list(trail)):
        a = 0.3 + 0.7 * (j + 1) / max(len(trail), 1)
        cv2.circle(mm, _w2m(x, y, W, Hh, m), 2, (int(255 * a * .5), int(128 * a), int(255 * a)), -1)
    for (x, y) in world_now: cv2.circle(mm, _w2m(x, y, W, Hh, m), 5, (255, 128, 0), -1)
    F = cv2.FONT_HERSHEY_SIMPLEX
    for txt, pos in (("CF", (W // 2 - 9, 30)), ("3B", (W - 26, Hh // 2)), ("1B", (6, Hh // 2)), ("HOME", (W // 2 - 16, Hh - 6))):
        cv2.putText(mm, txt, pos, F, .42, (200, 200, 200), 1)
    return mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", action="store_true", help="also detect people + plot field positions (feet)")
    ap.add_argument("--crop", type=int, nargs=4, default=None, metavar=("x0", "y0", "x1", "y1"))
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or time.strftime("drone_video/pnp_%Y%m%d_%H%M%S.mp4")
    period = 1.0 / a.fps

    from drone_feed import DroneFeed
    print("[live_pnp] loading models (foul-pose3 + rubber + infield) @960...", flush=True)
    foul, rub, inf = YOLO(PNP.FOUL), YOLO(PNP.RUB), YOLO(PNP.INF)
    person = None; writer = None; csv_file = None; trail = deque(maxlen=400)
    if a.track:
        person = YOLO(PERSON_MODEL)
        csv_path = a.out.rsplit(".", 1)[0] + ".positions.csv"
        csv_file = open(csv_path, "w", newline=""); writer = csv.writer(csv_file)
        writer.writerow(["t_sec", "conf", "u_px", "v_px", "x_ft", "y_ft"])
        print(f"[live_pnp] logging positions -> {csv_path}", flush=True)

    feed = DroneFeed(max_width=1280, max_fps=30); feed.start(threaded=True)
    while feed.latest is None:
        time.sleep(0.05)
    log = open(a.out.rsplit(".", 1)[0] + ".log", "a")
    def logln(m): line = f"[{time.strftime('%H:%M:%S')}] {m}"; print("[live_pnp] " + m, flush=True); log.write(line + "\n"); log.flush()
    logln(f"START out={a.out} track={a.track} crop={a.crop}")
    print(f"[live_pnp] live{' +TRACK' if a.track else ''}. recording -> {a.out}. press 'q' to stop.", flush=True)

    tmp = a.out + ".tmp.mp4"; vw = None
    last_id = None; last_new = time.time(); restarts = 0; errc = 0; solved = 0
    t_start = time.time(); proc_fps = 0.0; t_fps = time.time(); cnt = 0
    try:
        while True:
            t0 = time.perf_counter(); frame = feed.latest
            if frame is None or id(frame) == last_id:
                if cv2.waitKey(1) & 0xFF == ord("q"): break
                if time.time() - last_new > STALE:
                    restarts += 1; logln(f"feed stalled -> restart scrcpy (#{restarts})")
                    try: feed.stop()
                    except Exception: pass
                    try:
                        feed = DroneFeed(max_width=1280, max_fps=30); feed.start(threaded=True)
                        tw = time.time()
                        while feed.latest is None and time.time() - tw < 8: time.sleep(0.05)
                        last_new = time.time(); last_id = None
                    except Exception as e: logln(f"restart failed: {e}"); time.sleep(1.0)
                else: time.sleep(0.005)
                continue
            last_id = id(frame); last_new = time.time()
            try:
                img = frame.copy()
                if a.crop: x0, y0, x1, y1 = a.crop; img = img[y0:y1, x0:x1].copy()
                W, H = img.shape[1], img.shape[0]
                det, framing_ok = PNP.detect_parallel(foul, rub, inf, img, W, H, run_inf=True)
                pres = person(img, verbose=False, imgsz=PNP.IMGSZ)[0] if a.track else None
                npersons = int((pres.boxes.cls.cpu().numpy() == 0).sum()) if (pres is not None and pres.boxes is not None) else (0 if a.track else None)
                H_h = None; reproj = None
                if det is not None and framing_ok:
                    try:
                        Hh, resid = PNP.icp_infield(*det)
                        if np.isfinite(Hh).all() and resid < RESID_MAX and np.linalg.cond(Hh) < COND_MAX:
                            H_h = Hh; solved += 1
                            draw_field(img, Hh, det)
                            rc = (det[3] + det[4]) / 2; q = np.linalg.pinv(Hh) @ [rc[0], rc[1], 1]
                            reproj = float(np.linalg.norm(q[:2] / q[2] - [0, PNP.D]))
                    except Exception: H_h = None
                world = process_persons(img, pres, H_h, time.time() - t_start, writer, trail) if (a.track and H_h is not None) else []
                hud(img, proc_fps, framing_ok, reproj, npersons)
                if a.track:
                    mm = minimap(world, trail); img[8:8 + mm.shape[0], W - mm.shape[1] - 8:W - 8] = mm
                if vw is None:
                    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], img.shape[0]))
                vw.write(img); cv2.imshow("Live PnP homography  (q to quit)", img)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
                cnt += 1; now = time.time()
                if now - t_fps >= 1.0: proc_fps = cnt / (now - t_fps); cnt = 0; t_fps = now
            except Exception:
                errc += 1; logln(f"frame error #{errc}: {traceback.format_exc().splitlines()[-1]}")
            dt = time.perf_counter() - t0
            if dt < period: time.sleep(period - dt)
    finally:
        logln(f"STOP solved={solved} errors={errc} restarts={restarts}")
        log.close()
        try: feed.stop()
        except Exception: pass
        if vw is not None: vw.release()
        if csv_file is not None: csv_file.close()
        cv2.destroyAllWindows()
        if vw is not None and os.path.exists(tmp):
            subprocess.run(["ffmpeg", "-y", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out], capture_output=True)
            os.remove(tmp); print(f"[live_pnp] saved -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
