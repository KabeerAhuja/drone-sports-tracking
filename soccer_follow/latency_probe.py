#!/usr/bin/env python3
"""Measure how old the picture is, in one screenshot.

Point the DRONE'S CAMERA at your laptop screen while this is running. The
window shows a big millisecond clock on the left and the incoming video on
the right. The video will contain a picture of the clock -- an older one.

    latency = clock on the left  -  clock you can read inside the video

Take a screenshot (Cmd-Shift-4) and read both numbers off it. That is
glass-to-glass: sensor, OcuSync, phone, WebRTC, MediaMTX, decode, all of it.

    python3 latency_probe.py                    # ffmpeg reader (low latency)
    python3 latency_probe.py --reader opencv    # the old path, for comparison

Run it both ways and you will see what the reader is costing you. Anything
above about 0.4 s makes the 0.33 s dead-time compensation in controller.py a
polite fiction.
"""
import argparse, os, sys, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config

CLOCK_W = 620


def clock_panel(h, t0):
    """Big monotonic milliseconds. Monotonic, not wall time: it cannot jump."""
    p = np.zeros((h, CLOCK_W, 3), np.uint8)
    p[:] = (10, 12, 10)
    el = time.monotonic() - t0
    s = "%07.3f" % el
    cv2.putText(p, s, (18, h // 2 + 26), cv2.FONT_HERSHEY_SIMPLEX,
                2.4, (90, 240, 200), 5, cv2.LINE_AA)
    cv2.putText(p, "SECONDS ON THIS LAPTOP", (22, h // 2 + 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (150, 158, 150), 1, cv2.LINE_AA)
    cv2.putText(p, "point the drone camera here", (22, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (150, 158, 150), 1, cv2.LINE_AA)
    cv2.putText(p, "then screenshot and compare", (22, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (150, 158, 150), 1, cv2.LINE_AA)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--reader", choices=["ffmpeg", "opencv"], default="ffmpeg")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--auto", action="store_true",
                    help="measure it automatically instead of by screenshot: "
                         "the panel flashes a random pattern, and the lag that "
                         "best lines the video up with what was sent IS the "
                         "latency. Point the drone camera at the panel and wait "
                         "~25 s.")
    ap.add_argument("--max-lag", type=float, default=3.0)
    a = ap.parse_args()

    url = a.url or config.video_url()
    print(f"reader={a.reader}  url={url}")

    if a.reader == "ffmpeg":
        from stream import FFmpegReader
        src = FFmpegReader(url, log=os.path.join("logs", "ffmpeg_probe.log"))
        get = src.latest
        stop = src.stop
    else:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            raise SystemExit("cannot open " + url)
        holder = {}

        import threading
        def pump():
            while holder.get("run", True):
                ok, f = cap.read()
                if ok:
                    holder["f"], holder["t"] = f, time.monotonic()
        holder["run"] = True
        threading.Thread(target=pump, daemon=True).start()
        get = lambda: (holder.get("f"), holder.get("t", 0.0))
        def stop():
            holder["run"] = False
            cap.release()

    t0 = time.monotonic()
    win = "latency probe  --  point the drone camera at the left panel"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    n, last_n, last_rate_t, rate = 0, 0, time.monotonic(), 0.0

    # --- automatic mode ------------------------------------------------
    # Flash the panel on and off in a random pattern and watch for that same
    # pattern coming back through the drone. Whatever delay best lines the two
    # up IS the latency -- no OCR, no reading numbers off a screenshot, no
    # judgement call. Random rather than periodic on purpose: a square wave
    # correlates just as well at one period late as at zero.
    rng = np.random.default_rng(4)
    flash_hz = 8.0
    GX, GY = 12, 8              # grid cells across the incoming frame
    sent, seen = [], []       # (t, level) and (t, measured brightness)
    level = 1.0
    next_flip = 0.0

    try:
        while True:
            f, ft = get()
            if f is None:
                time.sleep(0.02)
                if time.monotonic() - t0 > 20:
                    raise SystemExit("no frames after 20 s -- is the stream up?")
                continue
            n += 1
            now = time.monotonic()
            if now - last_rate_t > 1.0:
                rate = (n - last_n) / (now - last_rate_t)
                last_n, last_rate_t = n, now

            if a.auto:
                if now >= next_flip:
                    level = float(rng.integers(0, 2))
                    next_flip = now + 1.0 / flash_hz
                sent.append((now, level))
                # Sample a GRID, not the centre. First version sampled the
                # middle of the frame and assumed the flashing panel was
                # there; pointed across a room the middle is carpet, and the
                # measurement quietly returns noise. Now every cell is tracked
                # and the one that actually saw the flashing wins -- so the
                # camera only has to have the screen somewhere in frame.
                small = cv2.resize(f, (GX, GY), interpolation=cv2.INTER_AREA)
                seen.append((ft or now,
                             small.mean(axis=2).astype(np.float32).ravel()))

            vid = f.copy()
            age = now - (ft or now)
            cv2.putText(vid, "%s  %.0f fps  frame age %.0f ms"
                        % (a.reader, rate, age * 1000),
                        (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                        (90, 240, 200), 2, cv2.LINE_AA)
            h, w = vid.shape[:2]
            if a.auto:
                # Flash the WHOLE window, with the video as a small inset. A
                # narrow panel beside a full-size video is a small target from
                # across a room, and the drone's own picture of the room --
                # which does not flash -- dominates the frame.
                out = np.empty((h, w, 3), np.uint8)
                out[:] = 245 if level > 0.5 else 6
                col = (0, 0, 0) if level > 0.5 else (210, 220, 210)
                cv2.putText(out, "POINT THE DRONE AT THIS SCREEN",
                            (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3,
                            cv2.LINE_AA)
                cv2.putText(out, "measuring  %4.1f s" % (now - t0),
                            (40, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2,
                            cv2.LINE_AA)
                iw = w // 4
                ih = int(iw * h / w)
                inset = cv2.resize(vid, (iw, ih))
                out[h - ih - 20:h - 20, w - iw - 20:w - 20] = inset
            else:
                out = np.hstack([clock_panel(h, t0), vid])
            cv2.imshow(win, out)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            limit = a.seconds or (25.0 if a.auto else 0.0)
            if limit and now - t0 > limit:
                break
    finally:
        stop()
        cv2.destroyAllWindows()

    if not a.auto:
        print("\nRead the two numbers off your screenshot:")
        print("  left panel   = now")
        print("  in the video = when that picture left the camera")
        print("  the difference is your true end-to-end latency")
        return

    if len(seen) < 60:
        print("not enough frames to measure")
        return

    st = np.array([p[0] for p in sent]); sv = np.array([p[1] for p in sent])
    rt = np.array([p[0] for p in seen])
    rv = np.stack([p[1] for p in seen])          # (frames, GX*GY)

    grid = np.arange(max(st[0], rt[0]), min(st[-1], rt[-1]), 0.005)
    S = np.interp(grid, st, sv)
    S = S - S.mean()
    S = S / (S.std() or 1)

    best = dict(corr=-9, lag=None, cell=None)
    lags = np.arange(0.0, a.max_lag, 0.005)
    for c in range(rv.shape[1]):
        R = np.interp(grid, rt, rv[:, c])
        if R.std() < 0.8:                 # this cell never changed: skip
            continue
        R = (R - R.mean()) / R.std()
        for lag_s in lags:
            k = int(round(lag_s / 0.005))
            if k >= len(grid) - 200:
                break
            v = float(np.dot(S[:len(S) - k], R[k:]) / (len(S) - k))
            if v > best["corr"]:
                best.update(corr=v, lag=float(lag_s), cell=c)

    if best["lag"] is None:
        print("\nNothing in the picture changed brightness with the panel.")
        print("Point the drone at the laptop screen -- it does not have to fill")
        print("the frame, but it does have to be visible.")
        return
    best_lag, best_c = best["lag"], best["corr"]
    cx_cell, cy_cell = best["cell"] % GX, best["cell"] // GX

    print("\n" + "=" * 52)
    print("  reader           %s" % a.reader)
    print("  frames decoded   %d  (%.0f fps)" % (n, rate))
    print("  END-TO-END LATENCY  %.0f ms   (correlation %.2f)"
          % (best_lag * 1000, best_c))
    print("  locked on grid cell %d,%d of %dx%d" % (cx_cell, cy_cell, GX, GY))
    print("=" * 52)
    if best_c < 0.3:
        print("  Weak correlation -- treat this as a rough number. Get the")
        print("  screen larger in the drone's view and re-run.")
    elif best_lag > 0.5:
        print("  Too slow to fly. T_DEAD_S is %.2f s; the controller cannot"
              % config.T_DEAD_S)
        print("  compensate for four times that.")
    else:
        print("  Workable. Set config.T_DEAD_S = %.2f to match."
              % round(best_lag, 2))


if __name__ == "__main__":
    main()
