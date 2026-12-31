#!/usr/bin/env python3
"""tracks.csv -> commands.csv, using the same Controller the live loop uses."""
import argparse, csv, math
from collections import Counter
import config
from controller import Controller


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shot", choices=list(config.SHOTS), default="side")
    ap.add_argument("--width", type=int, default=None,
                    help="pixel width the tracks were measured in. MUST match "
                         "the clip: bearings are pixels/focal_px and focal_px "
                         "scales with width.")
    ap.add_argument("--height", type=int, default=None)
    a = ap.parse_args()

    with open(a.tracks) as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    out = a.out or a.tracks.replace("_tracks.csv", "_commands.csv")

    ctl = Controller(a.shot, width=a.width, height=a.height)
    res = []
    for r in rows:
        seen = r["ok"] > 0.5
        c = ctl.step(r["t"],
                     r["cx"] if seen else None,
                     r["cy"] if seen else None,
                     r["diameter"] if seen else None)
        res.append(dict(frame=int(r["frame"]), t=round(r["t"], 4),
                        ex=round(c["ex"], 5), ey=round(c["ey"], 5),
                        range_m=("" if math.isnan(c["range_m"]) else round(c["range_m"], 2)),
                        yaw_rate=round(c["yaw_rate"], 4),
                        v_forward=round(c["v_forward"], 3),
                        v_lateral=round(c["v_lateral"], 3),
                        age_s=round(min(c["age_s"], 99.0), 3),
                        state=c["state"]))

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader(); w.writerows(res)

    print(f"wrote {out}   shot='{a.shot}'")
    for k, v in Counter(r["state"] for r in res).most_common():
        print(f"  {k:<10} {v:>5} frames  ({100*v/len(res):4.1f}%)")
    sat = sum(1 for r in res if abs(r["v_forward"]) >= config.LIMITS["v_forward"] - 1e-6)
    if sat:
        print(f"  !! forward velocity saturated on {sat} frames - lower k_forward")
    print("\nnext: python replay.py <clip>")


if __name__ == "__main__":
    main()
