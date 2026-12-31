#!/usr/bin/env python3
"""Generate a fake drone clip so you can test the whole pipeline before you fly.

A white ball rolls across green grass, a dark 'player' walks with it and
occasionally passes in front of it. Ball size matches ~10 m slant range.
"""
import argparse, math, cv2, numpy as np
import config, vidio

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="clips/synthetic.mp4")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()

    import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    W, H = config.PROC_W, config.PROC_H
    n = int(a.seconds * a.fps)
    vw = vidio.Writer(a.out, a.fps, (W, H))

    # ball diameter in px for a 10 m slant range
    d = config.BALL_DIAMETER_M * config.focal_px() / 10.0
    r = max(6, int(round(d / 2)))
    rng = np.random.default_rng(7)

    for i in range(n):
        t = i / a.fps
        # Dry grass, matched to the real footage rather than to what grass
        # "should" look like: measured H~26 S~68 V~143 on the 2026-09-05
        # clips. Lush green here would make the mock trivially easy and the
        # field trivially hard, which is the wrong way round for a test.
        frame = np.full((H, W, 3), (86, 132, 152), np.uint8)         # dry grass
        frame += rng.integers(-7, 8, (H, W, 3), dtype=np.int16).astype(np.uint8)

        # a couple of mowing stripes so there is some texture to fool a tracker
        for x0 in range(0, W, 260):
            cv2.rectangle(frame, (x0, 0), (x0 + 130, H), (92, 142, 168), -1)

        # sunlit bleached patches -- the exact thing that stole the lock from
        # the real detector. If the mock has none of these it cannot catch a
        # regression in the contrast test.
        for j in range(9):
            hx = int((j * 197 + 60) % W)
            hy = int((j * 131 + 90) % H)
            cv2.ellipse(frame, (hx, hy), (34, 19), j * 20, 0, 360,
                        (150, 186, 202), -1)

        # ball: drifts right, with a sinusoidal wobble
        bx = int(W * 0.22 + t * 92 + 40 * math.sin(t * 1.7))
        by = int(H * 0.58 + 26 * math.sin(t * 2.3))
        # Yellow ball, blown out on top and shadowed underneath, which is what
        # the real one looks like in sun and why D_SCALE exists.
        cv2.circle(frame, (bx, by), r, (70, 210, 235), -1)
        cv2.circle(frame, (bx, by + r // 3), (r), (40, 120, 140), -1)
        cv2.circle(frame, (bx, by - r // 4), int(r * 0.78), (150, 250, 252), -1)

        # player: trails just behind and left, crosses in front twice
        px = bx - int(58 + 40 * math.sin(t * 0.9))
        py = by - int(34)
        occl = (4.0 < t < 5.0) or (8.5 < t < 9.3)
        if occl:
            px = bx + int(6 * math.sin(t * 8))
        cv2.ellipse(frame, (px, py), (16, 40), 0, 0, 360, (38, 38, 58), -1)
        cv2.circle(frame, (px, py - 46), 12, (150, 120, 96), -1)

        vw.write(frame)

    path = vw.release()
    print(f"wrote {path}  ({n} frames, {W}x{H}, ball ~{2*r} px)")
    print("the ball is occluded around t=4.0-5.0 s and t=8.5-9.3 s")

if __name__ == "__main__":
    main()
