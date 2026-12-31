#!/usr/bin/env python3
"""Measure STICK_MS_PER_UNIT in about 90 seconds of hover.

This is the number that turns "0.23 of a stick" into metres per second. Until
it is measured, every gain in config.py is scaled by an unknown factor and no
amount of tuning means anything. It is currently a guess.

You do not need to take the props off. You need altitude and open space.

    1. Take off with the RC, normally. Climb to 12-15 m. Nothing else around.
    2. Hover, sticks centred, hands ON the controller.
    3. python3 calibrate.py --host <phone-ip> --live
    4. Do not touch the sticks unless you want it to stop.

It commands a symmetric pulse on one axis at a time -- positive, then an
equal negative -- so net drift over each axis is close to zero, and reads the
achieved velocity back out of telemetry. Ground-frame velocity is rotated
into the aircraft's own frame using the compass heading, so "forward" means
forward regardless of which way the nose is pointing.

ABORT: move any RC stick. WildBridge latches manual override the moment stick
input passes its deadzone -- it disables virtual stick and rejects every
autonomous command after that. That abort is in the aircraft, not in this
script, so it works even if the laptop or the wifi dies.
"""
import argparse, json, math, os, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config
from bridge import Bridge, discover, locate

AXES = ["forward", "lateral", "yaw", "vertical"]


def body_velocity(tele):
    """(forward, right, down) m/s in the AIRCRAFT's frame.

    Telemetry speed is ground-frame NED. Without rotating by heading you are
    measuring how fast it went north, which is only 'forward' by luck.
    """
    sp = tele.get("speed") or {}
    vx = float(sp.get("x", 0.0))       # north
    vy = float(sp.get("y", 0.0))       # east
    vz = float(sp.get("z", 0.0))       # down
    hdg = math.radians(float(tele.get("heading", 0.0)))
    fwd = vx * math.cos(hdg) + vy * math.sin(hdg)
    rgt = -vx * math.sin(hdg) + vy * math.cos(hdg)
    return fwd, rgt, vz


def sticks_for(axis, v):
    """(lx, ly, rx, ry) for a single-axis deflection."""
    return {
        "yaw":      (v, 0.0, 0.0, 0.0),
        "vertical": (0.0, v, 0.0, 0.0),
        "lateral":  (0.0, 0.0, v, 0.0),
        "forward":  (0.0, 0.0, 0.0, v),
    }[axis]


def measure(br, axis, stick, dwell, settle):
    """Hold `stick` for `dwell` s, return the achieved rate.

    Velocity axes take the median of the samples. Yaw does NOT differentiate
    per sample: telemetry arrives at 10 Hz while this loop runs at 20, so half
    the samples see an unchanged heading and report zero rate. Taking a median
    over an alternating stream of 0 and 2x gave 1.5x the true yaw rate in mock
    testing -- a confidently wrong number that would have been blamed on the
    aircraft. Instead: accumulate the total unwrapped heading change and divide
    by the time between the first and last change. Immune to sample rate.
    """
    lx, ly, rx, ry = sticks_for(axis, stick)
    t0 = time.monotonic()
    samples = []
    h_prev = None
    accum = 0.0
    t_first = t_last = None
    while time.monotonic() - t0 < dwell:
        br.sticks(lx, ly, rx, ry)
        tele = br.telemetry or {}
        if tele.get("isManualOverrideActive"):
            raise KeyboardInterrupt("manual override -- pilot took the sticks")
        now = time.monotonic()
        if now - t0 > settle:                 # skip the acceleration
            if axis == "yaw":
                h = float(tele.get("heading", 0.0))
                if h_prev is None:
                    h_prev, t_first = h, now
                elif h != h_prev:
                    accum += (h - h_prev + 540.0) % 360.0 - 180.0   # shortest way
                    h_prev, t_last = h, now
            else:
                f, r, dn = body_velocity(tele)
                samples.append({"forward": f, "lateral": r, "vertical": -dn}[axis])
        time.sleep(0.05)

    if axis == "yaw":
        if t_first is None or t_last is None or t_last <= t_first:
            return float("nan")
        return math.radians(accum) / (t_last - t_first)
    return st.median(samples) if samples else float("nan")


def hold_zero(br, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        br.sticks(0, 0, 0, 0)
        if (br.telemetry or {}).get("isManualOverrideActive"):
            raise KeyboardInterrupt("manual override — pilot took the sticks")
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--live", action="store_true",
                    help="actually command the aircraft. without it, dry run.")
    ap.add_argument("--axes", default="forward,lateral,yaw",
                    help="comma list from %s. vertical is off by default: it "
                         "trades altitude for a number you rarely use." % AXES)
    ap.add_argument("--steps", default="0.10,0.20",
                    help="stick deflections to test. Two points let you check "
                         "the response is actually linear.")
    ap.add_argument("--dwell", type=float, default=2.5)
    ap.add_argument("--settle", type=float, default=1.0)
    a = ap.parse_args()

    host = locate(a.host)      # config, then discovery, then a subnet scan
    br = Bridge(host=host, dry_run=not a.live)
    br.start_telemetry()

    print("waiting for telemetry ...")
    t0 = time.time()
    while time.time() - t0 < 8 and not br.telemetry:
        time.sleep(0.2)
    tele = br.telemetry or {}
    if not tele:
        raise SystemExit("no telemetry. is WildBridge open and on this network?")

    alt = (tele.get("location") or {}).get("altitude")
    mode = tele.get("flightMode")
    print(f"altitude {alt} m   flightMode {mode}   "
          f"manualOverride {tele.get('isManualOverrideActive')}")
    # Check EVERY precondition and report them together. Reporting one at a
    # time means the pilot fixes it, re-runs, and discovers the next one --
    # each round trip costing altitude, battery and daylight. Anything that
    # will stop this run should be visible on the first attempt.
    problems = []
    if a.live:
        if alt is None:
            problems.append("no altitude in telemetry")
        elif alt < 8.0:
            problems.append(
                "altitude is %.1f m; climb to 8 m or more. These are open-loop "
                "pulses and the aircraft drifts while they run." % alt)
        if tele.get("isManualOverrideActive"):
            problems.append(
                "manual override is LATCHED. You moved an RC stick at some "
                "point; WildBridge locks out autonomous commands until you "
                "clear it with the control on its Default Layout screen. It "
                "never clears itself.")
        fm = str(tele.get("flightMode", ""))
        if "SPORT" in fm:
            problems.append("flight mode is %s; switch the RC to Normal." % fm)
        bat = tele.get("batteryLevel")
        if isinstance(bat, int) and bat < 30:
            problems.append(
                "battery %d%%. This takes ~90 s of commanding plus the climb; "
                "start above 30%%." % bat)
    if problems:
        print("\nCannot calibrate yet -- %d thing%s to fix:\n"
              % (len(problems), "" if len(problems) == 1 else "s"))
        for i, m in enumerate(problems, 1):
            print("  %d. %s\n" % (i, m))
        return 1

    steps = [float(x) for x in a.steps.split(",")]
    axes = [x.strip() for x in a.axes.split(",") if x.strip()]
    for x in axes:
        if x not in AXES:
            raise SystemExit(f"unknown axis {x!r}")

    budget = sum(len(steps) * 2 * a.dwell for _ in axes)
    print(f"\n{'LIVE' if a.live else 'DRY RUN'}  axes={axes}  steps={steps}")
    print(f"about {budget + 6 * len(axes):.0f} s of commanding. "
          "Hands on the RC. Move a stick to stop everything.\n")
    if a.live:
        br.enable_vs()
        time.sleep(0.5)

    out, rows = {}, []
    try:
        for axis in axes:
            hold_zero(br, 2.0)
            per_unit = []
            for s in steps:
                pos = measure(br, axis, +s, a.dwell, a.settle)
                hold_zero(br, 1.5)
                neg = measure(br, axis, -s, a.dwell, a.settle)
                hold_zero(br, 1.5)
                # average the two directions: cancels wind and any trim bias
                rate = (abs(pos) + abs(neg)) / 2.0
                unit = "rad/s" if axis == "yaw" else "m/s"
                print(f"  {axis:9s} stick {s:+.2f} -> {pos:+.3f} {unit} | "
                      f"{-s:+.2f} -> {neg:+.3f} {unit} | mean |rate| {rate:.3f}")
                rows.append(dict(axis=axis, stick=s, pos=pos, neg=neg, rate=rate))
                if s > 0:
                    per_unit.append(rate / s)
            if per_unit:
                out[axis] = st.median(per_unit)
                if len(per_unit) > 1:
                    spread = max(per_unit) / max(1e-9, min(per_unit))
                    if spread > 1.35:
                        print(f"  !! {axis}: response is not linear "
                              f"({spread:.2f}x between steps). Treat the number "
                              f"as approximate and re-run at the deflection you "
                              f"actually fly.")
    except KeyboardInterrupt as e:
        print(f"\nSTOPPED: {e}")
    finally:
        for _ in range(6):
            br.zero(); time.sleep(0.02)
        br.close()

    if not out:
        print("\nnothing measured.")
        return 1

    print("\n" + "=" * 58)
    print("Put this in config.py:\n")
    cur = dict(config.STICK_MS_PER_UNIT)
    merged = {k: round(out.get(k, cur[k]), 2) for k in cur}
    print("STICK_MS_PER_UNIT = dict(" + ", ".join(
        f"{k}={v}" for k, v in merged.items()) + ")")
    print("\nmeasured vs the guess that is in there now:")
    for k in cur:
        if k in out:
            print(f"  {k:9s} {out[k]:6.2f}   (guess was {cur[k]:.2f}, "
                  f"{out[k]/cur[k]:.2f}x)")
        else:
            print(f"  {k:9s}   --     (not measured, keeping {cur[k]:.2f})")

    path = os.path.join("logs", time.strftime("calib_%Y%m%d_%H%M%S.json"))
    os.makedirs("logs", exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(measured=out, rows=rows, steps=steps,
                       dwell=a.dwell, settle=a.settle), f, indent=2)
    print(f"\nraw: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
