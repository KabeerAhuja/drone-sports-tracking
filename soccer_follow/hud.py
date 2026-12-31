#!/usr/bin/env python3
"""Flight-test HUD: the clip, plus exactly what the aircraft would be told.

This is the artefact to watch before the first flight. Every number on screen
is read straight out of controller.py and pushed through the same arithmetic
live.py uses to build the stick packet, so what you see in the stick boxes is
literally the string that would go to POST /send/stick.

    python3 hud.py clips/<clip>.MP4 --shot side --out clips/<clip>_hud.mp4
    python3 hud.py clips/<clip>.MP4 --start 20 --seconds 40      # a segment

What to look for, in order:
  1. Does the marker stay on the ball? Everything below is meaningless if not.
  2. Do the sticks move the way you would move them? If the ball is left of
     centre, yaw must go left. Confirm the SIGN before you ever arm.
  3. How often is a stick pinned to the STICK_SCALE ring? Pinned means the
     controller wants more authority than you have allowed it. On the ground
     that is fine. In the air it means the drone cannot keep up.
  4. Watch the state banner through a dropout. COASTING fades the commands
     out; HOLD is a hard zero. Neither should ever produce a jump when the
     ball comes back.
"""
import argparse, json, math, os, subprocess, sys, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config
from controller import Controller
from detector import BallDetector

# BGR
INK    = (238, 240, 236)
DIM    = (150, 158, 150)
PANEL  = (26, 30, 26)
TEAL   = (196, 180, 60)
AMBER  = (60, 165, 235)
RED    = (72, 62, 220)
GREEN  = (110, 200, 130)
GREY   = (110, 116, 110)

STATE_COLOR = dict(TRACKING=GREEN, COASTING=AMBER, HOLD=RED,
                   NO_LOCK=GREY, MIN_RANGE=AMBER, NO_VIDEO=RED)

F = cv2.FONT_HERSHEY_SIMPLEX
FD = cv2.FONT_HERSHEY_DUPLEX


def txt(img, s, org, scale=0.45, color=INK, thick=1, font=F):
    """Always shadowed. Half of this HUD sits on sunlit grass, and unshadowed
    1 px text on sunlit grass is unreadable in exactly the conditions you will
    be reviewing footage in -- outdoors, on a phone."""
    cv2.putText(img, s, org, font, scale, (12, 14, 12), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def line2(img, a, b, color, thick=1):
    cv2.line(img, a, b, (12, 14, 12), thick + 2, cv2.LINE_AA)
    cv2.line(img, a, b, color, thick, cv2.LINE_AA)


def panel(img, x, y, w, h, alpha=0.72):
    sub = img[y:y + h, x:x + w]
    if sub.size == 0:
        return
    box = np.full(sub.shape, PANEL, np.uint8)
    cv2.addWeighted(box, alpha, sub, 1 - alpha, 0, sub)


def stick_box(img, x, y, size, vx, vy, clamp, label, xlab, ylab,
              live=True):
    """One RC gimbal. vx/vy are stick units in [-1, 1] BEFORE the clamp.

    The dotted ring is STICK_SCALE -- the authority ceiling in config. The dot
    is where the stick actually ends up after clamping; the hollow ring is
    where the controller wanted it. When those two separate, you are saturated.
    """
    cx, cy = x + size // 2, y + size // 2
    r = size // 2 - 6
    cv2.rectangle(img, (x, y), (x + size, y + size), (128, 136, 128), 1)
    cv2.line(img, (cx - r, cy), (cx + r, cy), (96, 104, 96), 1)
    cv2.line(img, (cx, cy - r), (cx, cy + r), (96, 104, 96), 1)
    # authority ring: the STICK_SCALE ceiling from config
    rc = int(r * clamp)
    for a in range(0, 360, 9):
        p = (int(cx + rc * math.cos(math.radians(a))),
             int(cy + rc * math.sin(math.radians(a))))
        cv2.circle(img, p, 1, (150, 158, 150), -1)

    wx, wy = float(np.clip(vx, -1, 1)), float(np.clip(vy, -1, 1))
    px, py = int(cx + r * wx), int(cy - r * wy)          # up is +throttle/+pitch
    sx = float(np.clip(vx, -clamp, clamp))
    sy = float(np.clip(vy, -clamp, clamp))
    qx, qy = int(cx + r * sx), int(cy - r * sy)

    pinned = abs(vx) > clamp + 1e-6 or abs(vy) > clamp + 1e-6
    col = AMBER if pinned else (TEAL if live else GREY)
    if pinned:
        cv2.circle(img, (px, py), 7, (90, 130, 190), 1, cv2.LINE_AA)  # wanted
    cv2.line(img, (cx, cy), (qx, qy), col, 2, cv2.LINE_AA)
    cv2.circle(img, (qx, qy), 6, col, -1, cv2.LINE_AA)
    txt(img, label, (x, y - 7), 0.44, INK)
    txt(img, xlab, (x + size - 30, y + size + 15), 0.38, DIM)
    txt(img, ylab, (x, y + size + 15), 0.38, DIM)
    return pinned


def bar(img, x, y, w, v, lim, label, unit, color):
    """Signed bar, centred, with the limit as the full width."""
    h = 9
    cv2.rectangle(img, (x, y), (x + w, y + h), (58, 64, 58), 1)
    mid = x + w // 2
    cv2.line(img, (mid, y), (mid, y + h), (85, 92, 85), 1)
    f = float(np.clip(v / lim, -1, 1)) if lim else 0.0
    n = int((w // 2 - 1) * f)
    if abs(n) > 0:
        cv2.rectangle(img, (mid, y + 1), (mid + n, y + h - 1), color, -1)
    txt(img, label, (x, y - 4), 0.44, INK)
    txt(img, "%+.2f %s" % (v, unit), (x + w + 8, y + h - 1), 0.46, INK)
    if abs(v) >= lim - 1e-6:
        txt(img, "MAX", (x + w + 92, y + h - 1), 0.44, AMBER)


def strip(img, x, y, w, h, hist, key, lim, color, label):
    """Rolling trace of one channel."""
    cv2.rectangle(img, (x, y), (x + w, y + h), (58, 64, 58), 1)
    mid = y + h // 2
    cv2.line(img, (x, mid), (x + w, mid), (72, 78, 72), 1)
    if len(hist) > 1:
        n = len(hist)
        pts = []
        for i, c in enumerate(hist):
            v = float(np.clip(c.get(key, 0.0) / lim, -1, 1))
            pts.append((int(x + w * i / max(1, n - 1)), int(mid - v * (h / 2 - 2))))
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)
    txt(img, label, (x + 4, y + 12), 0.42, INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--shot", default="side", choices=list(config.SHOTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = whole clip")
    ap.add_argument("--vertical", default="forward",
                    choices=["forward", "gimbal", "angle"])
    ap.add_argument("--alt", type=float, default=None,
                    help="altitude AGL you flew this clip at, in metres. Give "
                         "it and the HUD also shows the range from GEOMETRY "
                         "(altitude + camera pitch + where the ball sits in "
                         "frame), next to the range from the ball's diameter. "
                         "The two are independent, so their ratio is D_SCALE "
                         "measured off footage you already have.")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        raise SystemExit("cannot open %s" % a.clip)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if a.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    n_max = int(a.seconds * fps) if a.seconds else 0

    out = a.out or (os.path.splitext(a.clip)[0] + "_hud.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", "%dx%d" % (W, H), "-r", "%.3f" % fps, "-i", "-",
         "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)

    det = BallDetector()
    ctl = Controller(a.shot, width=W, height=H, vertical_mode=a.vertical)
    sc = config.STICK_MS_PER_UNIT
    clamp = config.STICK_SCALE
    shot = config.SHOTS[a.shot]

    hist = []
    HIST = int(fps * 10)          # 10 s of trace
    i = 0
    pinned_frames = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = a.start + i / fps
        b = det.detect(frame)
        c = ctl.step(t, b["cx"] if b else None, b["cy"] if b else None,
                     b["d"] if b else None, alt_m=a.alt,
                     gimbal_pitch_deg=-abs(shot["camera_pitch_deg"])
                     if a.vertical == "forward" else None)

        # the exact arithmetic live.py uses to build the packet
        lx = c["yaw_rate"] / sc["yaw"]
        ly = c["v_vertical"] / sc["vertical"]
        rx = c["v_lateral"] / sc["lateral"]
        ry = c["v_forward"] / sc["forward"]
        packet = ",".join("%.4f" % float(np.clip(v, -clamp, clamp))
                          for v in (lx, ly, rx, ry))

        hist.append(c)
        if len(hist) > HIST:
            hist.pop(0)

        # ---------------- draw on the image -------------------------------
        cxr, cyr = W // 2, H // 2
        line2(frame, (cxr - 22, cyr), (cxr + 22, cyr), (235, 238, 235), 1)
        line2(frame, (cxr, cyr - 22), (cxr, cyr + 22), (235, 238, 235), 1)
        # the deadband box: inside this, the controller commands nothing.
        # if the ball sits inside it and the drone still drifts, the problem
        # is trim or wind, not the tracker.
        db = int(config.DEADBAND * ctl.f_px)
        cv2.rectangle(frame, (cxr - db - 1, cyr - db - 1),
                      (cxr + db + 1, cyr + db + 1), (12, 14, 12), 3)
        cv2.rectangle(frame, (cxr - db, cyr - db), (cxr + db, cyr + db),
                      (190, 196, 190), 1)

        state = c["state"]
        scol = STATE_COLOR.get(state, INK)

        # Intent arrow: where the aircraft is being told to go, drawn from the
        # centre of frame. THIS is the sign check. Ball left of centre must
        # produce an arrow pointing left. Get this wrong and the drone runs
        # away from the ball at full authority, which is the one failure mode
        # that ends with a walk across the field.
        ax = c["yaw_rate"] / max(1e-6, config.LIMITS["yaw_rate"])
        ay = c["v_forward"] / max(1e-6, config.LIMITS["v_forward"])
        if abs(ax) > 0.02 or abs(ay) > 0.02:
            tipx = int(cxr + 110 * float(np.clip(ax, -1, 1)))
            tipy = int(cyr - 110 * float(np.clip(ay, -1, 1)))
            cv2.arrowedLine(frame, (cxr, cyr), (tipx, tipy), (12, 14, 12), 6,
                            cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(frame, (cxr, cyr), (tipx, tipy), scol, 3,
                            cv2.LINE_AA, tipLength=0.25)
        if b:
            p = (int(b["cx"]), int(b["cy"]))
            r_mark = max(10, int(b["d"] * 0.9))
            cv2.circle(frame, p, r_mark, (12, 14, 12), 4, cv2.LINE_AA)
            cv2.circle(frame, p, r_mark, scol, 2, cv2.LINE_AA)
            line2(frame, (cxr, cyr), p, scol, 1)
        elif c["state"] in ("COASTING", "HOLD") and ctl.ex is not None:
            p = (int(cxr + ctl.ex * ctl.f_px), int(cyr + ctl.ey * ctl.f_px))
            if 0 <= p[0] < W and 0 <= p[1] < H:
                cv2.circle(frame, p, 14, scol, 1, cv2.LINE_AA)
                txt(frame, "coast", (p[0] + 18, p[1] + 4), 0.4, scol)

        # ---------------- top banner --------------------------------------
        panel(frame, 0, 0, W, 40)
        txt(frame, state, (14, 28), 0.72, scol, 2, FD)
        txt(frame, "%s shot   alt %.0f m   pitch %.0f deg"
            % (a.shot.upper(), shot["altitude_m"], shot["camera_pitch_deg"]),
            (160, 27), 0.5, INK)
        rng = c["range_m"]
        txt(frame, "range %s" % ("--" if (rng is None or math.isnan(rng))
                                 else "%.1f m" % rng), (W - 500, 27), 0.54, INK)
        txt(frame, "bearing  x %+5.1f  y %+5.1f deg"
            % (math.degrees(c["ex"]), math.degrees(c["ey"])),
            (W - 370, 27), 0.54, INK)
        txt(frame, "t %6.2f s" % t, (W - 105, 27), 0.52, INK)
        if a.alt is not None:
            rg = c.get("range_geom_m", float("nan"))
            gd = c.get("ground_m", float("nan"))
            th = c.get("theta_deg", float("nan"))
            panel(frame, 0, 40, 360, 26)
            txt(frame, "GEOMETRY  theta %s   slant %s   ground %s" % (
                "--" if math.isnan(th) else "%.1f deg" % th,
                "--" if math.isnan(rg) else "%.1f m" % rg,
                "--" if math.isnan(gd) else "%.1f m" % gd),
                (14, 58), 0.46, AMBER)

        # ---------------- command panel (right) ---------------------------
        PW, PH = 300, 250
        px0, py0 = W - PW - 10, (72 if a.alt is not None else 50)
        panel(frame, px0, py0, PW, PH)
        txt(frame, "COMMANDS", (px0 + 12, py0 + 20), 0.46, INK, 1, FD)
        bar(frame, px0 + 12, py0 + 42, 150, c["yaw_rate"],
            config.LIMITS["yaw_rate"], "yaw rate", "r/s", TEAL)
        bar(frame, px0 + 12, py0 + 74, 150, c["v_forward"],
            config.LIMITS["v_forward"], "forward", "m/s", TEAL)
        bar(frame, px0 + 12, py0 + 106, 150, c["v_lateral"],
            config.LIMITS["v_lateral"], "lateral", "m/s", TEAL)
        bar(frame, px0 + 12, py0 + 138, 150, c["v_vertical"],
            config.LIMITS["v_vertical"], "vertical", "m/s", GREY)
        strip(frame, px0 + 12, py0 + 162, PW - 24, 36, hist,
              "yaw_rate", config.LIMITS["yaw_rate"], TEAL, "yaw, last 10 s")
        strip(frame, px0 + 12, py0 + 204, PW - 24, 36, hist,
              "v_forward", config.LIMITS["v_forward"], AMBER, "forward, last 10 s")

        # ---------------- stick panel (bottom left) -----------------------
        SW, SH = 430, 190
        sx0, sy0 = 10, H - SH - 10
        panel(frame, sx0, sy0, SW, SH)
        txt(frame, "WHAT GOES TO THE AIRCRAFT", (sx0 + 14, sy0 + 24),
            0.5, INK, 1, FD)
        p1 = stick_box(frame, sx0 + 24, sy0 + 52, 104, lx, ly, clamp,
                       "LEFT", "yaw", "thr")
        p2 = stick_box(frame, sx0 + 158, sy0 + 52, 104, rx, ry, clamp,
                       "RIGHT", "roll", "pitch")
        if p1 or p2:
            pinned_frames += 1
            txt(frame, "PINNED", (sx0 + 290, sy0 + 84), 0.52, AMBER, 1, FD)
            txt(frame, "at %.2f" % clamp, (sx0 + 290, sy0 + 104), 0.44, DIM)
        else:
            txt(frame, "ring %.2f" % clamp, (sx0 + 288, sy0 + 84), 0.48, INK)
            txt(frame, "STICK_SCALE", (sx0 + 288, sy0 + 104), 0.42, DIM)
        txt(frame, "POST /send/stick   lx,ly,rx,ry", (sx0 + 14, sy0 + SH - 28),
            0.44, INK)
        txt(frame, packet, (sx0 + 14, sy0 + SH - 8), 0.56,
            AMBER if (p1 or p2) else INK, 1, FD)

        # ---------------- disarmed watermark ------------------------------
        txt(frame, "OFFLINE REPLAY - NOTHING IS ARMED", (14, H - SH - 30),
            0.5, (170, 178, 170))

        ff.stdin.write(frame.tobytes())
        i += 1
        if n_max and i >= n_max:
            break

    cap.release()
    ff.stdin.close(); ff.wait()
    dur = i / fps
    rep = ctl.scale_est.report()
    if rep:
        print("D_SCALE implied by geometry vs diameter on this clip: "
              "%.3f  (config says %.2f, %d samples)"
              % (rep["d_scale"], rep["current"], rep["samples"]))
    print(json.dumps(dict(out=out, frames=i, seconds=round(dur, 1),
                          size="%dx%d" % (W, H),
                          pinned_pct=round(100 * pinned_frames / max(1, i), 1),
                          wall_s=round(time.time() - t0, 1)), indent=2))


if __name__ == "__main__":
    main()
