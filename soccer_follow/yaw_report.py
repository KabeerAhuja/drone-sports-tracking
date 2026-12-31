"""Step response of the YAW loop alone. Fly with --yaw-only, then run this.

    ./run.sh live.py --host <phone-ip> --live --record --yaw-only --k-yaw 1.8
    ./run.sh yaw_report.py

WHY THIS EXISTS
---------------
Every settle time measured so far has been a mixture of two loops. With the
rail running, the aircraft translates underneath the yaw loop while it is
settling, so the number belongs to neither. --yaw-only holds station and
lets the camera do all the work, which makes the step response mean
something.

THE MEASUREMENT
---------------
Nudge the ball sideways. `ex` (the ball's horizontal angle off boresight)
steps, and the yaw loop drives it back to zero. That is a clean first-order
step response, and the three numbers that describe it are:

  rise      seconds from the step to first crossing back inside the band
  overshoot how far past centre it went, as a fraction of the step
  settle    seconds until it STAYS inside the band

Sweep k_yaw with --k-yaw and read these off. The gain you want is the
largest one whose overshoot stays under about 15% -- past that the loop is
ringing and the footage shows it.
"""
import csv
import glob
import math
import statistics as st
import sys

BAND_DEG = 4.0        # inside this counts as centred
STEP_DEG = 8.0        # a step must be at least this big to be worth scoring
HOLD_S = 1.0          # must stay inside the band this long to count settled
WINDOW_S = 12.0       # give up on a step after this


def load(path):
    out = []
    for r in csv.DictReader(open(path)):
        if r.get("mission") != "RAIL":
            continue
        if r.get("armed") not in ("1", "True", "true"):
            continue
        def f(k):
            try:
                return float(r[k])
            except Exception:
                return None
        ex = f("ex_raw")
        out.append(dict(t=f("t"),
                        ex=math.degrees(ex) if ex is not None else None,
                        yawr=f("yaw_rate"), lean=f("lean_deg"),
                        vl=f("v_lateral"), vf=f("v_forward"),
                        k=f("k_yaw"),
                        seen=r.get("seen") in ("1", "True", "true")))
    return out


def steps(rows):
    out = []
    n = len(rows)
    i = 1
    while i < n:
        r = rows[i]
        if r["ex"] is None or not r["seen"] or abs(r["ex"]) < STEP_DEG:
            i += 1
            continue
        e0 = r["ex"]
        sign = 1 if e0 > 0 else -1
        peak = abs(e0)
        opp = 0.0
        first_in = None
        settled = None
        j = i
        while j < n and rows[j]["t"] - r["t"] < WINDOW_S:
            e = rows[j]["ex"]
            if e is None or not rows[j]["seen"]:
                j += 1
                continue
            if abs(e) > peak and (1 if e > 0 else -1) == sign:
                peak = abs(e)          # the step is still growing
                i = j                  # ...so this is the real start
                e0 = e
            if (1 if e > 0 else -1) != sign:
                opp = max(opp, abs(e))
            if abs(e) <= BAND_DEG:
                if first_in is None:
                    first_in = rows[j]["t"]
                if settled is None:
                    settled = rows[j]["t"]
            else:
                settled = None
            if settled is not None and rows[j]["t"] - settled >= HOLD_S:
                break
            j += 1
        if settled is None or first_in is None:
            i = j + 1
            continue
        out.append(dict(t=r["t"], step=abs(e0),
                        rise=first_in - r["t"],
                        overshoot=opp / max(1e-6, abs(e0)),
                        settle=settled - r["t"]))
        i = j + 1
    return out


def report(path):
    rows = load(path)
    if len(rows) < 40:
        print("%s: no usable armed RAIL segment" % path.split("/")[-1])
        return
    span = rows[-1]["t"] - rows[0]["t"]
    seen = 100.0 * sum(1 for r in rows if r["seen"]) / len(rows)
    moved = [max(abs(r["vl"] or 0), abs(r["vf"] or 0)) for r in rows]
    print("=" * 62)
    print("%s   %.0f s   ball seen %.0f%%" % (path.split("/")[-1], span, seen))
    if moved:
        print("  translation command median %.2f m/s  "
              "(should be ~0 on a --yaw-only flight)" % st.median(moved))
    ex = [abs(r["ex"]) for r in rows if r["ex"] is not None and r["seen"]]
    if ex:
        print("  |ex| median %.1f  p90 %.1f deg   <- the steady-state error"
              % (st.median(ex), sorted(ex)[9 * len(ex) // 10]))
    yr = [r["yawr"] for r in rows if r["yawr"] is not None]
    if len(yr) > 2:
        flips = sum(1 for i in range(1, len(yr))
                    if yr[i] * yr[i - 1] < 0 and abs(yr[i]) > 0.05)
        print("  yaw |rate| median %.2f rad/s, %d direction changes in %.0f s"
              % (st.median([abs(x) for x in yr]), flips, span))

    # If the flight swept the gain, score each value separately -- that is
    # the whole point of one battery, several gains.
    ks = sorted(set(r["k"] for r in rows if r["k"] is not None))
    if len(ks) > 1:
        print("\n  GAIN SWEEP -- %d values flown" % len(ks))
        print("    k_yaw   steps   rise    overshoot   settle   |ex| median")
        for kv in ks:
            sub = [r for r in rows if r["k"] == kv]
            sq = steps(sub)
            e = [abs(r["ex"]) for r in sub if r["ex"] is not None and r["seen"]]
            if not sq:
                print("    %5.2f      0     -- no scoreable step --   %5.1f d"
                      % (kv, st.median(e) if e else float("nan")))
                continue
            print("    %5.2f   %5d  %5.2f s   %5.0f%%     %5.2f s    %5.1f d"
                  % (kv, len(sq), st.median([x["rise"] for x in sq]),
                     100 * st.median([x["overshoot"] for x in sq]),
                     st.median([x["settle"] for x in sq]),
                     st.median(e) if e else float("nan")))
        print("\n  Pick the largest k_yaw whose overshoot is under ~15%.")
        return

    sp = steps(rows)
    print("\n  steps found: %d  (a step is the ball nudged past %.0f deg)"
          % (len(sp), STEP_DEG))
    if not sp:
        print("  -> nothing to score. Nudge the ball sideways so it leaves")
        print("     the middle of frame, then let it settle. Repeat 5-6x.")
        return
    print("\n    t      step    rise   overshoot   settle")
    for a in sp:
        print("  %6.1f  %5.1f d  %5.2f s   %5.0f%%    %5.2f s"
              % (a["t"], a["step"], a["rise"], 100 * a["overshoot"],
                 a["settle"]))
    print("\n  MEDIAN   rise %.2f s   overshoot %.0f%%   settle %.2f s"
          % (st.median([a["rise"] for a in sp]),
             100 * st.median([a["overshoot"] for a in sp]),
             st.median([a["settle"] for a in sp])))
    import config
    print("  gains:   k_yaw %.2f   lead %.2f   rate cap %.2f rad/s"
          % (config.RAIL["k_yaw"], config.RAIL["lead_yaw_ex_s"],
             config.RAIL["yaw_rate_max"]))
    ov = 100 * st.median([a["overshoot"] for a in sp])
    if ov < 5:
        print("\n  -> no overshoot at all. There is headroom: raise k_yaw.")
    elif ov < 15:
        print("\n  -> this is the edge of good. One more step up and check.")
    else:
        print("\n  -> ringing. Back k_yaw off, or add lead.")


if __name__ == "__main__":
    args = sys.argv[1:] or [sorted(glob.glob("logs/live_*.csv"))[-1]]
    for p in args:
        report(p)
