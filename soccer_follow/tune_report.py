"""Score one flight's RAIL segment the same way every time, so gains can be
compared across flights instead of argued about.

    ./run.sh tune_report.py                    # newest flight
    ./run.sh tune_report.py logs/live_*.csv    # compare several

WHY THIS EXISTS
---------------
Tuning by watching the drone does not converge. Every flight has different
wind, a different stand-off, a different amount of walking, and the eye
cannot separate "the loop overshot" from "he changed direction". Six flights
in, nobody can say whether a gain change helped.

So the protocol is fixed and the scoring is fixed:

  1. arm with the ball 3-4 m off to one side, STAND STILL, let it centre,
     hold still 10 s
  2. repeat 3x, alternating sides
  3. walk 20 m steady, stop, hold 10 s
  4. turn, walk back, stop, hold 10 s

The still periods are the measurement. This finds them automatically -- a
STILL period is one where the ball's own speed along the rail is near zero --
and reports, for each approach into one:

  overshoot   how far past centre it went, as a fraction of where it started
  settle      seconds from leaving the band to staying inside it
  residual    how far off centre it sat once settled

Those three are the whole of "no overshoot, no undershoot". Everything else
in the report is context for why a number might be misleading.
"""
import csv
import glob
import math
import statistics as st
import sys

import config

SETTLED_M = 0.5          # inside this counts as centred
STILL_MS = 0.35          # ball speed below this counts as standing still
MIN_STILL_S = 3.0        # a still period must last this long to be scored
MIN_APPROACH_M = 1.2     # ignore wobbles smaller than this
NUDGE_SKIP_S = 2.5       # the ball moving is what CREATES the approach; the
                         # first seconds of every approach are that motion,
                         # so the stillness test starts after it. Must exceed
                         # the ball_speed window (1 s) or the nudge leaks in.
STILL_FRAC = 0.70        # this share of the tested ticks must be below STILL_MS


def load(path):
    rows = list(csv.DictReader(open(path)))
    def f(r, k):
        try:
            return float(r[k])
        except Exception:
            return None
    out = []
    for r in rows:
        if r.get("mission") != "RAIL":
            continue
        if r.get("armed") not in ("1", "True", "true"):
            continue
        out.append(dict(lean=f(r, "lean_deg"), yawr=f(r, "yaw_rate"),
                        yawlim=r.get("yaw_lim") in ("1", "True", "true"),
                        unwind=f(r, "unwind"), k=f(r, "k_yaw"),
                        t=f(r, "t"), err=f(r, "north_err_m"),
                        ball_v=f(r, "north_err_m") is not None and 0.0,
                        seen=r.get("seen") in ("1", "True", "true"),
                        state=r.get("state"), d=f(r, "diameter"),
                        vlat=f(r, "v_lateral"), ex=f(r, "ex_raw"),
                        ey=f(r, "ey_raw"), age=f(r, "frame_age_s"),
                        along=f(r, "along_m")))
    return out


def ball_speed(rows, i, w=20):
    """The ball's own speed along the rail, from drone position + offset."""
    j = max(0, i - w)
    a, b = rows[j], rows[i]
    if None in (a["along"], b["along"], a["err"], b["err"]):
        return None
    dt = b["t"] - a["t"]
    if dt <= 0:
        return None
    return ((b["along"] + b["err"]) - (a["along"] + a["err"])) / dt


def approaches(rows):
    """Find every settle-into-still and measure it."""
    out = []
    i = 0
    n = len(rows)
    while i < n:
        r = rows[i]
        if r["err"] is None or not r["seen"] or abs(r["err"]) < MIN_APPROACH_M:
            i += 1
            continue
        # an approach starts here; find where it settles and stays
        e0 = r["err"]
        sign = 1 if e0 > 0 else -1
        peak_opp = 0.0
        settled_at = None
        j = i
        while j < n and rows[j]["t"] - r["t"] < 25.0:
            e = rows[j]["err"]
            if e is None:
                j += 1
                continue
            if (1 if e > 0 else -1) != sign:
                peak_opp = max(peak_opp, abs(e))
            if abs(e) <= SETTLED_M:
                if settled_at is None:
                    settled_at = rows[j]["t"]
            else:
                settled_at = None
            if settled_at is not None and rows[j]["t"] - settled_at > 2.0:
                break
            j += 1
        if settled_at is None:
            i += 1
            continue
        # Was the ball still while the drone flew to it? The nudge that
        # started the approach is not part of the answer -- it is the input.
        # Test from NUDGE_SKIP_S in, through the settled tail, which is where
        # a chase (ball still walking away) would show up.
        t_from = r["t"] + NUDGE_SKIP_S
        tail = min(n, j + 60)
        sp = [abs(s) for s in (ball_speed(rows, k) for k in range(i, tail)
                               if rows[k]["t"] >= t_from) if s is not None]
        frac = (sum(1 for x in sp if x < STILL_MS) / len(sp)) if sp else 0.0
        still = len(sp) >= 20 and frac >= STILL_FRAC
        resid = [abs(rows[k]["err"]) for k in range(j, tail)
                 if rows[k]["err"] is not None]
        out.append(dict(t=r["t"], e0=abs(e0),
                        overshoot=peak_opp / max(1e-6, abs(e0)),
                        settle=settled_at - r["t"],
                        residual=st.median(resid) if resid else float("nan"),
                        still=still, still_frac=frac,
                        v_med=st.median(sp) if sp else float("nan")))
        i = j + 1
    return out


def report(path):
    rows = load(path)
    if len(rows) < 40:
        print("%s: no usable RAIL segment" % path.split("/")[-1])
        return
    span = rows[-1]["t"] - rows[0]["t"]
    tracked = sum(1 for r in rows if r["state"] == "TRACKING")
    print("=" * 62)
    print("%s   %.0f s on the rail" % (path.split("/")[-1], span))
    print("  tracking %.0f%%   ball %.1f px median   video %.0f ms median"
          % (100.0 * tracked / len(rows),
             st.median([r["d"] for r in rows if r["d"]]) if any(r["d"] for r in rows) else float("nan"),
             1000 * st.median([r["age"] for r in rows if r["age"] is not None and r["age"] < 10])))
    vl = [abs(r["vlat"]) for r in rows if r["vlat"] is not None]
    cap = config.LIMITS["v_lateral"]
    if vl:
        print("  lateral command: median %.2f, at the %.1f cap on %.0f%% of ticks"
              % (st.median(vl), cap, 100.0 * sum(1 for x in vl if x >= cap - 0.02) / len(vl)))
    # ---- the cascade. Inner loop owns ex, outer owns lean; if the two are
    # properly separated in time the ball sits centred while the lean drifts
    # slowly back through zero. A lean that pins at the leash means the rail
    # is not keeping up and yaw is carrying the whole axis alone.
    ex = [abs(math.degrees(r["ex"])) for r in rows
          if r["ex"] is not None and r["seen"]]
    lean = [r["lean"] for r in rows if r["lean"] is not None]
    if ex and lean:
        alean = sorted(abs(x) for x in lean)
        lim = config.RAIL["max_lean_deg"]
        pinned = 100.0 * sum(1 for r in rows if r["yawlim"]) / len(rows)
        print("\n  CASCADE   yaw %s" % ("ON" if config.RAIL["yaw_track"] else "OFF"))
        print("    inner (yaw)  ball off centre: median %.1f  p90 %.1f deg"
              % (st.median(ex), sorted(ex)[9 * len(ex) // 10]))
        print("    outer (rail) lean off square: median %.1f  p90 %.1f deg"
              " (leash %.0f, pinned %.0f%% of ticks)"
              % (st.median(alean), alean[9 * len(alean) // 10], lim, pinned))
        # The order the whole thing depends on: centre the ball with yaw
        # FIRST, and only then let the rail unwind the lean. `unwind` is how
        # far the rail is switched in, 0 to 1.
        on  = [abs(r["lean"]) for r in rows
               if r["unwind"] is not None and r["unwind"] > 0.6
               and r["lean"] is not None]
        off = [abs(r["lean"]) for r in rows
               if r["unwind"] is not None and r["unwind"] < 0.2
               and r["lean"] is not None]
        gate = [r["unwind"] for r in rows if r["unwind"] is not None]
        if gate:
            print("    unwind gate  rail switched in on %.0f%% of ticks"
                  % (100.0 * sum(1 for x in gate if x > 0.6) / len(gate)))
        if on and off:
            print("                 lean while centring %.1f deg, "
                  "while unwinding %.1f deg  <- the second must be smaller"
                  % (st.median(off), st.median(on)))
        yr = [r["yawr"] for r in rows if r["yawr"] is not None]
        if len(yr) > 2:
            flips = sum(1 for i in range(1, len(yr))
                        if yr[i] * yr[i - 1] < 0 and abs(yr[i]) > 0.05)
            print("    smoothness   yaw |rate| median %.2f rad/s, %d direction "
                  "changes in %.0f s" % (st.median([abs(x) for x in yr]),
                                         flips, span))

    # If the flight swept the rail gain, score each value separately -- the
    # outer-loop equivalent of the yaw bench. The logged column carries
    # whichever gain was being swept.
    ks = sorted(set(r["k"] for r in rows if r["k"] is not None))
    if len(ks) > 1:
        print("\n  GAIN SWEEP -- %d values flown" % len(ks))
        print("    gain   approaches   overshoot   settle   residual")
        for kv in ks:
            sub = [r for r in rows if r["k"] == kv]
            sq = [a for a in approaches(sub) if a["still"]]
            if not sq:
                print("    %5.2f        0     -- no step big enough to score"
                      " (see holding, below)" % kv)
                continue
            print("    %5.2f    %5d       %5.0f%%    %5.1f s   %5.2f m"
                  % (kv, len(sq),
                     100 * st.median([a["overshoot"] for a in sq]),
                     st.median([a["settle"] for a in sq]),
                     st.median([a["residual"] for a in sq])))

        # Once the loop tracks well the step-response scorer starves: the
        # error never grows to the 1.2 m it needs. That is success, not
        # failure, and flight 160723 nearly had me read it backwards. So
        # report HOLDING as well -- how tightly each gain keeps station,
        # which stays meaningful however good the tracking gets.
        print("\n    gain   |offset| med  p90   |lean| med  p90   |ex| med"
              "   over 1.2 m")
        for kv in ks:
            sub = [r for r in rows if r["k"] == kv]
            ne = [abs(r["err"]) for r in sub if r["err"] is not None]
            ln = [abs(r["lean"]) for r in sub if r["lean"] is not None]
            ex2 = [abs(math.degrees(r["ex"])) for r in sub
                   if r["ex"] is not None and r["seen"]]
            if not (ne and ln):
                continue
            print("    %5.2f   %6.2f m %6.2f   %6.1f %6.1f d   %5.1f d"
                  "    %3.0f%%"
                  % (kv, st.median(ne), sorted(ne)[9 * len(ne) // 10],
                     st.median(ln), sorted(ln)[9 * len(ln) // 10],
                     st.median(ex2) if ex2 else float("nan"),
                     100.0 * sum(1 for x in ne if x > MIN_APPROACH_M) / len(ne)))
        print("\n  Best gain = smallest offset and smallest lean, without"
              " |ex| getting worse.")
        return

    ap = approaches(rows)
    good = [a for a in ap if a["still"]]
    print("\n  approaches found: %d, of which %d with the ball actually still"
          % (len(ap), len(good)))
    if not good:
        print("  -> nothing scoreable. Ball speed per rejected approach:")
        for a in ap:
            print("     t=%6.1f  still %3.0f%% of ticks, median %.2f m/s"
                  % (a["t"], 100 * a["still_frac"], a["v_med"]))
        print("     The protocol needs the STILL periods: centre it, then")
        print("     stand still for 10 s before moving again.")
        return
    print("\n    t     from    overshoot   settle   residual")
    for a in good:
        print("  %6.1f  %5.2f m   %5.0f%%    %5.1f s   %5.2f m"
              % (a["t"], a["e0"], 100 * a["overshoot"], a["settle"], a["residual"]))
    print("\n  MEDIAN   overshoot %.0f%%   settle %.1f s   residual %.2f m"
          % (100 * st.median([a["overshoot"] for a in good]),
             st.median([a["settle"] for a in good]),
             st.median([a["residual"] for a in good])))
    if config.RAIL["yaw_track"]:
        print("  gains:   k_yaw %.2f   k_along_yaw %.2f   dead-zone %.2f m/s"
              % (config.RAIL["k_yaw"], config.RAIL["k_along_yaw"],
                 config.RAIL["v_dead_ms"]))
    else:
        print("  gains:   k_along %.2f  lead %.2f  k_ff %.1f"
              % (config.RAIL["k_along"], config.RAIL["lead_along_s"],
                 config.RAIL["k_ff"]))


if __name__ == "__main__":
    args = sys.argv[1:] or [sorted(glob.glob("logs/live_*.csv"))[-1]]
    for p in args:
        report(p)
