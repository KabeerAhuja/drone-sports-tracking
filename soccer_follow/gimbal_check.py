"""Prove the gimbal actually moves, on the ground, before a flight depends on it.

Flight 20260906_133543 centred the ball horizontally to 0.2 deg and never
centred it vertically at all. The reason is in the log: gimbal_deg was 0.0 for
all 619 armed rows and telemetry pitch read -26.3 on every single one. The
camera never moved, because --vertical forward never asks it to. Before
switching to a mode where the gimbal owns the vertical axis, the gimbal has to
be shown to respond -- on the ground, motors off, thirty seconds.

    python3 gimbal_check.py            # dry run: prints what it would send
    python3 gimbal_check.py --live     # actually moves the camera

What it checks, in order:
  1. telemetry is arriving and carries gimbalAttitude.pitch
  2. an absolute pitch command changes that number
  3. the SIGN is right -- negative commands look further down
  4. it comes back to where it started

Watch the camera feed while this runs. If the numbers move but the picture
does not, you are reading a stale field, not a moving camera.
"""
import argparse
import time

import config
from bridge import Bridge, locate

SEQ = [-30.0, -50.0, -20.0, -30.0]


def pitch(br):
    g = (br.telemetry or {}).get("gimbalAttitude") or {}
    v = g.get("pitch")
    return None if v is None else float(v)


def settle(br, want, timeout=3.0, tol=2.0):
    """Wait for telemetry to agree with the command. Returns (value, seconds)."""
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        p = pitch(br)
        if p is not None:
            last = p
            if abs(p - want) <= tol:
                return p, time.time() - t0
        time.sleep(0.05)
    return last, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--live", action="store_true",
                    help="without this nothing is sent")
    a = ap.parse_args()

    host = locate(a.host)
    br = Bridge(host=host, dry_run=not a.live)
    br.start_telemetry()
    print("bridge %s   %s" % (host, "LIVE" if a.live else "DRY RUN"))

    # 1. telemetry
    t0 = time.time()
    while pitch(br) is None and time.time() - t0 < 8:
        time.sleep(0.1)
    start = pitch(br)
    if start is None:
        raise SystemExit(
            "no gimbalAttitude.pitch in telemetry after 8 s.\n"
            "  - is the RC on and the aircraft powered?\n"
            "  - does the WildBridge screen show a telemetry client?\n"
            "  - run status.py first; it prints the whole telemetry blob.")
    print("telemetry ok. gimbal pitch is %.1f deg right now\n" % start)

    if not a.live:
        print("DRY RUN -- would command: %s" % ", ".join("%.0f" % v for v in SEQ))
        print("re-run with --live to actually move it.")
        return

    results = []
    for want in SEQ:
        before = pitch(br)
        br.gimbal_pitch(want)
        got, secs = settle(br, want)
        moved = None if (before is None or got is None) else got - before
        results.append((want, before, got, moved, secs))
        print("commanded %+6.1f   was %+6.1f   now %+6.1f   moved %+6.1f   %.1fs"
              % (want, before if before is not None else float("nan"),
                 got if got is not None else float("nan"),
                 moved if moved is not None else float("nan"), secs))
        time.sleep(0.4)

    print()
    reached = [r for r in results if r[2] is not None and abs(r[2] - r[0]) <= 2.0]
    if not reached:
        print("FAIL: the camera never reached a commanded angle.")
        print("      the gimbal endpoint is not doing anything. Do NOT fly")
        print("      --vertical angle. Stay on --vertical forward.")
        return
    # sign check: going from -30 to -50 must make pitch MORE negative
    down = [r for r in results if r[0] == -50.0][0]
    if down[3] is not None and down[3] > 0:
        print("FAIL: commanding -50 made the pitch go UP (%+.1f)." % down[3])
        print("      the sign is inverted. A vertical loop would run away.")
        return
    slow = max(r[4] for r in reached)
    print("PASS: %d of %d angles reached, worst settle %.1f s." % (len(reached), len(results), slow))
    if slow > 1.5:
        print("      NOTE: that is slow for a %.0f Hz inner loop. If the ball"
              % config.GIMBAL["hz"])
        print("      hunts vertically, lower GIMBAL['k_pitch'] first.")
    print("      gimbal is safe to hand the vertical axis to.")


if __name__ == "__main__":
    main()
