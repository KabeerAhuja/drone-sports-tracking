#!/usr/bin/env python3
"""clip + tracks.csv + commands.csv -> overlay.mp4

This is your entire debugging tool. Watch it. If the arrow points where you
would have wanted the drone to go, your gains are fine. If it twitches, or
lags, or swings past centre, fix that here - not in the air.
"""
import argparse, csv, math, os
import cv2, numpy as np
import config, vidio

INK   = (232, 235, 228)
TEAL  = (200, 150, 30)     # BGR
AMBER = (40, 150, 220)
RED   = (70, 60, 200)
GREEN = (110, 190, 130)
DIM   = (205, 212, 205)


def load(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--commands", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()

    base = os.path.splitext(a.clip)[0]
    tracks = {int(r["frame"]): r for r in load(a.tracks or base + "_tracks.csv")}
    cmds   = {int(r["frame"]): r for r in load(a.commands or base + "_commands.csv")}
    out    = a.out or base + "_overlay.mp4"

    cap, fps, _real = vidio.open_clip(a.clip)
    W = int(config.PROC_W * a.scale); H = int(config.PROC_H * a.scale)
    vw = vidio.Writer(out, fps, (W, H))
    cx0, cy0 = W // 2, H // 2
    db_px = config.DEADBAND * config.focal_px() * a.scale
    trail = []
    i = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (W, H))
        frame = (frame * 0.72).astype(np.uint8)          # dim so overlay reads

        tr, cm = tracks.get(i), cmds.get(i)

        # --- frame centre + deadband -------------------------------------
        cv2.line(frame, (cx0 - 26, cy0), (cx0 + 26, cy0), DIM, 2)
        cv2.line(frame, (cx0, cy0 - 26), (cx0, cy0 + 26), DIM, 2)
        cv2.rectangle(frame, (int(cx0 - db_px), int(cy0 - db_px)),
                             (int(cx0 + db_px), int(cy0 + db_px)), DIM, 1)

        # --- the ball -----------------------------------------------------
        if tr and float(tr["ok"]) > 0.5:
            bx, by = float(tr["cx"]) * a.scale, float(tr["cy"]) * a.scale
            r = max(4, float(tr["diameter"]) * a.scale / 2)
            trail.append((int(bx), int(by)))
            cv2.circle(frame, (int(bx), int(by)), int(r) + 5, TEAL, 2)
            cv2.line(frame, (cx0, cy0), (int(bx), int(by)), TEAL, 1)
        else:
            trail.append(None)
        for k in range(1, len(trail)):
            if trail[k] and trail[k-1] and k > len(trail) - 45:
                cv2.line(frame, trail[k-1], trail[k], TEAL, 1)

        # --- commanded motion --------------------------------------------
        if cm:
            state = cm["state"]
            vf = float(cm["v_forward"]); yr = float(cm["yaw_rate"])
            col = {"TRACKING": GREEN, "COASTING": AMBER,
                   "HOLD": RED, "MIN_RANGE": RED, "NO_LOCK": DIM}.get(state, DIM)
            ax, ay = cx0, H - 90
            cv2.arrowedLine(frame, (ax, ay), (ax, int(ay - vf * 26)), col, 3,
                            tipLength=0.28)
            cv2.arrowedLine(frame, (ax, ay), (int(ax + yr * 190), ay), col, 3,
                            tipLength=0.28)
            cv2.circle(frame, (ax, ay), 4, col, -1)
            cv2.putText(frame, "fwd", (ax + 8, ay - 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            cv2.putText(frame, "yaw", (ax + 62, ay + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

            hud = [f"{state}",
                   f"v_fwd   {vf:+5.2f} m/s",
                   f"yaw     {yr:+5.2f} rad/s",
                   f"range   {cm['range_m'] or '--':>5} m",
                   f"age     {float(cm['age_s']):5.2f} s",
                   f"t       {float(cm['t']):5.2f} s"]
            for j, line in enumerate(hud):
                c = col if j == 0 else INK
                cv2.putText(frame, line, (16, 30 + j * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, c, 1, cv2.LINE_AA)

        vw.write(frame)
        i += 1

    cap.release(); out = vw.release()
    print(f"wrote {out}  ({i} frames)")
    print("open it and watch the arrows. green = tracking, amber = coasting,")
    print("red = given up. the grey box is the deadband: inside it, no command.")


if __name__ == "__main__":
    main()
