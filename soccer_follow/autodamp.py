"""Learn the damping constant from flight, across flights.

WHAT IT IS TUNING
-----------------
config.LEAD_YAW_S / LEAD_VERT_S: how many seconds of error-rate the controller
feeds forward. It is the damping coefficient, in seconds.

    u = k_p * (e + LEAD * de/dt)

  raise it  -> more damped: approaches slower, overshoots less, hunts less
  lower it  -> more eager: catches a moving ball sooner, rings more

HOW IT LEARNS
-------------
It scores APPROACHES, not clock time.

The first version averaged error over fixed 8-second windows. That was wrong,
and flight 155921 showed why: a window is dominated by how far off the ball
started, which has nothing to do with damping. Two textbook overshoots both
scored 0.168 and taught it nothing.

So an episode is now one approach: the moment the error goes outside
START_RAD, through to the moment it has stayed inside SETTLE_RAD for
SETTLE_HOLD_S. From flight 155921, in degrees of bearing error:

    +19.5 -> +9.7 -> -6.3 -> -5.2 -> -1.1 -> +0.6     overshoot 32%, 7 s
    -17.2 -> -13.2 -> +3.4 -> +7.4 -> +8.0 -> -0.6    overshoot 47%, 9 s

    score = overshoot_fraction + settle_seconds / SETTLE_REF_S

The two terms pull opposite ways, which is the point. Overshoot alone would
drive LEAD to infinity, because a loop that crawls never overshoots. Settle
time alone would drive it to zero, because the fastest way to reach the target
is to go flying past it. The sum has a minimum in between.

Scores go in logs/autodamp_<axis>.json, which survives the flight. One flight
gives one score per arming -- three or four -- so the table only starts
meaning something after several flights. That is the whole reason it is a
file and not a variable.

Between episodes it hill-climbs: sit on the best value measured so far, try a
neighbour every few episodes, preferring whichever has been measured least.
Movement is capped at one grid step, so the loop is never handed a value it
has not crept up to.

WHAT IT WILL NOT DO
-------------------
  * tune while the ball is not being tracked, or while orbiting -- the orbit
    injects its own yaw, which is not the loop's doing
  * move more than one step (0.10 s) per window
  * leave [MIN, MAX]
  * change anything at all until a window has MIN_SAMPLES of real tracking

Every change is printed and logged, so a flight can always be read back
knowing which constant was in force.
"""
import json
import math
import os
import time


class AutoDamp:
    GRID = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10]
    START_RAD = 0.10         # 5.7 deg. Outside this, an approach has begun.
    SETTLE_RAD = 0.035       # the control deadband: inside it, nothing is
                             # commanded, so this IS "arrived".
    SETTLE_HOLD_S = 2.0      # must stay inside SETTLE_RAD this long to count
    SETTLE_REF_S = 10.0      # settle time is divided by this, so 10 s of
                             # settling costs the same as 100% overshoot
    MAX_EPISODE_S = 25.0     # longer than this and something else is wrong
    MIN_TRACK_FRAC = 0.60    # of the episode must be real tracking
    EXPLORE_EVERY = 4        # episodes between deliberate probes
    MIN_WINDOWS = 2          # scores before a value may pull the tuner
    MARGIN = 0.03            # must beat where we are by this to move

    def __init__(self, axis="yaw", start=0.50, path=None, enabled=True):
        self.axis = axis
        self.enabled = enabled
        self.path = path or os.path.join("logs", "autodamp_%s.json" % axis)
        self.lead = self._snap(start)
        self.table = {}            # "0.50" -> [n, mean_score]
        self.windows = 0
        self._load()
        self._reset_window(None)     # t0 is set by the first update()
        self.changes = []

    # ---------------------------------------------------------------- io
    def _load(self):
        try:
            with open(self.path) as fh:
                d = json.load(fh)
            self.table = d.get("table", {})
            self.windows = int(d.get("windows", 0))
            if d.get("lead"):
                self.lead = self._snap(float(d["lead"]))
        except Exception:
            pass

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w") as fh:
                json.dump(dict(axis=self.axis, lead=self.lead,
                               windows=self.windows, table=self.table), fh,
                          indent=1)
        except Exception:
            pass

    # ------------------------------------------------------------- guts
    def _snap(self, v):
        return min(self.GRID, key=lambda g: abs(g - v))

    def _reset_window(self, now):
        self.t0 = now
        self.ep = None            # None = not currently in an approach

    def update(self, now, tracking, err, freeze=False):
        """One control tick.

        tracking: is the ball actually being tracked right now
        err:      the bearing error this axis is driving to zero, radians
        freeze:   do not learn from this tick (orbiting, disarmed, ...)
        Returns the LEAD to use, always.
        """
        if not self.enabled:
            return self.lead
        if self.t0 is None or now < self.t0:
            self._reset_window(now)
        self.t0 = now

        if freeze or err is None:
            self.ep = None        # an interrupted approach is not a data point
            return self.lead
        mag = abs(err)

        if self.ep is None:
            # An approach starts when the error is genuinely out, and only
            # while we can see the ball -- otherwise the "approach" is the
            # coast estimate drifting, which is not the loop's doing.
            if tracking and mag > self.START_RAD:
                self.ep = dict(t0=now, e0=err, sign=1 if err > 0 else -1,
                               peak_opp=0.0, n=0, n_track=0, settled_at=None)
            return self.lead

        ep = self.ep
        ep["n"] += 1
        if tracking:
            ep["n_track"] += 1
        # overshoot = how far past zero it went, on the far side
        if (1 if err > 0 else -1) != ep["sign"]:
            ep["peak_opp"] = max(ep["peak_opp"], mag)

        if mag <= self.SETTLE_RAD:
            if ep["settled_at"] is None:
                ep["settled_at"] = now
            elif now - ep["settled_at"] >= self.SETTLE_HOLD_S:
                self._close_episode(now, ep)
                self.ep = None
        else:
            ep["settled_at"] = None

        if now - ep["t0"] > self.MAX_EPISODE_S:
            self.ep = None        # never settled; no usable score
        return self.lead

    def _close_episode(self, now, ep):
        if ep["n"] < 10 or ep["n_track"] < self.MIN_TRACK_FRAC * ep["n"]:
            return
        overshoot = ep["peak_opp"] / max(1e-6, abs(ep["e0"]))
        settle = (ep["settled_at"] - ep["t0"])
        score = overshoot + settle / self.SETTLE_REF_S

        key = "%.2f" % self.lead
        prev = self.table.get(key, [0, 0.0])
        cnt = prev[0] + 1
        mean = prev[1] + (score - prev[1]) / cnt
        self.table[key] = [cnt, mean]
        self.windows += 1

        nxt = self._choose()
        print("\n[autodamp %s] approach from %.1f deg: overshoot %.0f%%, "
              "settled in %.1f s -> score %.2f"
              % (self.axis, math.degrees(abs(ep["e0"])), 100 * overshoot,
                 settle, score))
        if nxt != self.lead:
            self.changes.append((round(now, 1), self.lead, nxt, round(score, 3)))
            print("             LEAD %.2f -> %.2f s" % (self.lead, nxt))
            self.lead = nxt
        self._save()

    def _choose(self):
        """Move one step toward the best value we have actually measured.

        Deliberately sticky. The score of a single window is noisy -- the
        crossing count especially -- so a value has to be measured at least
        MIN_WINDOWS times before it can pull us, and it has to beat where we
        already are by MARGIN before we move at all. Without both of those the
        thing ping-pongs between neighbours forever and never accumulates
        enough samples anywhere to tell them apart.
        """
        i = self.GRID.index(self.lead)
        cur_key = "%.2f" % self.lead
        ranked = {k: v for k, v in self.table.items()
                  if v[0] >= self.MIN_WINDOWS}
        if not ranked:
            return self.lead

        best_key = min(ranked, key=lambda k: ranked[k][1])
        cur = self.table.get(cur_key)
        better = (cur is None or cur[0] < self.MIN_WINDOWS
                  or ranked[best_key][1] < cur[1] - self.MARGIN)

        if better and self._snap(float(best_key)) != self.lead:
            j = self.GRID.index(self._snap(float(best_key)))
            return self.GRID[i + (1 if j > i else -1)]

        # Sitting on the best we know of. Every so often, go and measure a
        # neighbour -- otherwise the first value to get lucky keeps the crown
        # simply because nothing else was ever tried.
        if self.windows % self.EXPLORE_EVERY == 0:
            nbrs = [k for k in (i - 1, i + 1) if 0 <= k < len(self.GRID)]
            if nbrs:
                thin = min(nbrs, key=lambda k:
                           self.table.get("%.2f" % self.GRID[k], [0])[0])
                if (self.table.get("%.2f" % self.GRID[thin], [0])[0]
                        < 0.6 * self.table.get(cur_key, [1])[0]):
                    return self.GRID[thin]
        return self.lead

    def report(self):
        if not self.table:
            return "[autodamp %s] no approaches scored yet" % self.axis
        rows = sorted(self.table.items(), key=lambda kv: float(kv[0]))
        best = min(self.table, key=lambda k: self.table[k][1])
        out = ["[autodamp %s] %d approaches over all flights, now at %.2f s"
               % (self.axis, self.windows, self.lead),
               "   lead   approaches   mean score   (lower is better)"]
        for k, (n, m) in rows:
            out.append("   %-6s %9d      %.3f%s"
                       % (k, n, m, "   <- best" if k == best else ""))
        return "\n".join(out)
