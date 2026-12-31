"""Arm once, and the drone runs the whole sequence itself.

    ASCEND -> SEARCH -> ACQUIRE -> RAIL

  ASCEND   climb to the target altitude, camera parked at 30 deg
  SEARCH   yaw slowly in place, panning, until the ball is found
  RAIL     move along the line only, pacing the ball as it is dribbled

THE RAIL IS SET WHEN YOU ARM, NOT WHEN THE BALL IS FOUND.

That is the whole point: you fly the aircraft to where you want the line,
arm, and the north-south line through THAT spot is the rail. Where the ball
happens to be when the search finds it has nothing to do with where the shot
should be flown from.

It also removes a whole failure mode. The previous version waited for the
ball to be centred within 2.6 degrees on both axes for two unbroken seconds
before it would commit to a line. Flight 112314 sat trying to satisfy that
for 88 seconds and never managed it -- the longest run was 1.45 s, because
horizontal error was hunting at a 6 degree median and one dropped frame
restarted the clock. There is nothing to wait for now.

WHY A RAIL WORKS WITHOUT A MAP
------------------------------
The aircraft never needs to know where the ball is on the field. It needs one
number: how far north or south of it the ball is. That falls straight out of
things already being measured every frame --

    heading  h        from telemetry
    bearing  b = h + ex        ex is the ball's bearing error in frame
    ground   R = alt / tan(theta)      alt from telemetry, theta from the
                                       parked gimbal and the ball's height
                                       in frame
    north offset = R * cos(b)

Drive that to zero by moving north or south, and the aircraft ends up abreast
of the ball. No GPS fix on the ball, no map, no D_SCALE. When it is abreast
and pointing at the ball, its heading is due east or west and cos(b) is zero,
so the loop is self-consistent.

THE CROSS-TRACK TOLERANCE IS NOT SLOP
-------------------------------------
With the camera locked at 30 degrees, the aircraft cannot change its distance
to the ball without leaving the line -- and if the ball is dribbled toward or
away from the line, its depression angle changes and it slides up or down out
of frame. So the east-west tolerance is spent deliberately: a metre or two of
give, used to hold the vertical framing. Past that it refuses and the ball is
allowed to drift in frame instead. The line is the point of the shot.

PLANNED, NOT BUILT YET: a yaw/translation cascade on X
------------------------------------------------------
Today the X axis is one loop: horizontal frame error -> rail velocity, with
yaw held square to the line and doing no tracking at all. That is deliberate
and it is what should be made to work first.

The intended end state is a cascade with two inputs on X:

    inner (fast)   yaw centres the ball. Primary objective: the ball is in
                   the middle of the frame, now, because the camera can
                   rotate far faster than the aircraft can translate.
    outer (slow)   rail velocity flies the aircraft to the position where
                   the yaw offset is zero. Secondary objective: unwind the
                   yaw back to perpendicular.

The two must be separated in TIME, not just in role -- the inner loop fast,
the outer loop several times slower -- otherwise they fight over the same
error and the result is the "lean" hack that was tried and removed: yaw
leaning toward the ball with nothing to unwind it, which just made yaw a
third controller chasing what the rail was already chasing.

Do not start this until the two simple loops hold the ball reliably. A
cascade built on an inner loop that does not work is two problems.

WHAT IT WILL NOT DO
-------------------
  * fly outside +/- RAIL["max_along_m"] of where the rail was locked
  * leave +/- RAIL["cross_tol_m"] of the line
  * do anything at all without GPS position and heading
  * keep tracking a ball it has not seen for LOST_S -- it stops, holds, and
    goes back to SEARCH from where it stands
"""
import math
import time

import config

R_EARTH = 6378137.0


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _clip(v, lim):
    return float(max(-lim, min(lim, v)))


def valid_fix(lat, lon):
    """Is this a real GPS position?

    WildBridge reports latitude 0.0, longitude 0.0 before the aircraft has a
    fix, and `lon is not None` happily accepts it. Flight 151252 anchored its
    rail on Null Island: cross-track then read -9,927,921 m and the
    along-track governor, seeing the drone 4.2 million metres north of its
    arming point, refused every northward command for the rest of the flight.
    The aircraft sat still while the ball drifted 3.9 m off centre.
    """
    if lat is None or lon is None:
        return False
    if abs(lat) < 0.001 and abs(lon) < 0.001:
        return False               # Null Island, i.e. no fix yet
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


class Rate:
    """Rate of a signal that arrives more slowly than the loop runs.

    Heading, GPS and altitude come off this aircraft at 2 Hz; the control
    loop runs at 20 Hz. Differentiating with the loop's dt divides a real
    change by a tenth of the time it actually took, so nine ticks read
    exactly zero and the tenth reads ten times the truth. Fed through
    k_ff = 0.8 that puts a 10x spike into the velocity command twice a
    second, for ever -- and through the yaw feedforward as well. That, not
    the gains, is what made these flights erratic, and it was invisible
    because every logged column still looked plausible.

    So: differentiate only when the value actually CHANGES, divide by the
    time since it last changed, and low-pass with a time constant in
    seconds rather than a per-tick fraction.
    """

    def __init__(self, tau_s=0.6, max_abs=None):
        self.tau = tau_s
        self.max_abs = max_abs
        self.v = 0.0
        self._val = None
        self._t = None

    def reset(self):
        self.v = 0.0
        self._val = self._t = None

    def update(self, value, now):
        if value is None:
            return self.v
        if self._val is None:
            self._val, self._t = value, now
            return self.v
        if value == self._val:
            return self.v              # no new sample; hold, do not read 0
        span = now - self._t
        raw = (value - self._val) / span if span > 0 else 0.0
        self._val, self._t = value, now
        if self.max_abs is None or abs(raw) < self.max_abs:
            a = 1.0 - math.exp(-span / self.tau)
            self.v += a * (raw - self.v)
        return self.v


def latlon_to_ne(lat, lon, lat0, lon0):
    """Metres north and east of a reference point. Flat-earth, which is exact
    enough over the tens of metres a rail spans."""
    dn = math.radians(lat - lat0) * R_EARTH
    de = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    return dn, de


def world_to_body(v_north, v_east, heading_deg):
    """World NE velocity -> body (forward, right), for Virtual Stick."""
    h = math.radians(heading_deg)
    c, s = math.cos(h), math.sin(h)
    return (c * v_north + s * v_east,        # forward
            -s * v_north + c * v_east)       # right / lateral


class Mission:
    ASCEND, SEARCH, ACQUIRE, RAIL, BLOCKED = (
        "ASCEND", "SEARCH", "ACQUIRE", "RAIL", "BLOCKED")

    def __init__(self, alt_target, park_deg):
        self.alt_target = alt_target
        self.park_deg = abs(park_deg)
        self.reset()

    def reset(self):
        self.state = self.ASCEND
        self.t_state = None
        self.note = ""
        self.lock_n = 0            # consecutive believable detections
        self.steady_since = None
        self.lost_since = None
        self.lat0 = self.lon0 = None    # the rail, set at ARM
        self.rail_bearing = 0.0         # deg. 0 = the old north/south rail.
        self.side = 0                   # +1 ball is east of the line, -1 west
        self.search_dir = 1.0
        self.search_swept = 0.0
        self.along_m = 0.0
        self.cross_m = 0.0
        self.north_err = float("nan")
        self.prev_north_err = None
        self.ball_vn = 0.0         # the ball's speed along the rail, m/s
        self.last_vn = 0.0
        self.hold_head = None      # heading held on the rail, deg
        self.gimbal_want = None    # gimbal pitch this state wants, deg (neg)
        self.gim_saturated = False
        self.lean_deg = 0.0
        self.ball_vn_slow = 0.0
        self.last_yaw = 0.0        # last commanded yaw rate, rad/s
        self.prev_ey = None
        self.d_ey = 0.0
        self.unwind_frac = 0.0     # 1 = ball centred, outer loop at full gain
        self.centred_since = None  # when ex first came inside centred_rad
        self.range_m = config.RAIL["nominal_range_m"]   # last tick's range
        self.prev_ex = None        # inner (yaw) loop
        self.d_ex = 0.0
        self.yaw_saturated = False
        self.trim_m = 0.0          # kept at 0: the line does not move
        self.gim_i = 0.0           # integrated gimbal tilt, deg off the park
        self.prev_ne_t = None
        self.prev_ball_n = None
        self.r_ball = Rate(tau_s=0.8, max_abs=config.RAIL["ball_v_max"])
        self.r_nerr = Rate(tau_s=0.8)
        self.r_ex   = Rate(tau_s=0.3, max_abs=3.0)
        self.r_ey   = Rate(tau_s=0.3, max_abs=3.0)
        self.d_north = 0.0         # low-passed rate of the north offset
        self.bad_since = None      # telemetry missing since
        self.good_since = None     # ...and back since
        self.resume_to = None      # where BLOCKED came from

    # ------------------------------------------------------------------
    def _go(self, state, now, note=""):
        if state != self.state:
            self.state = state
            self.t_state = now
            self.note = note
            print("\n[mission] %s%s" % (state, ("  -- " + note) if note else ""))

    def step(self, now, c, tl, alt, seen, dt):
        """One control tick.

        c    the controller's output for this frame (yaw_rate, v_forward, ...)
        tl   the telemetry blob
        alt  altitude, metres, or None
        seen is the ball being tracked right now

        Returns a dict of commands to REPLACE the controller's translation
        terms, or None to leave them alone. Yaw is always taken from the
        controller except while searching.
        """
        if self.t_state is None:
            self.t_state = now
        el = now - self.t_state

        loc = (tl or {}).get("location") or {}
        lat, lon = loc.get("latitude"), loc.get("longitude")
        head = (tl or {}).get("heading")
        if head is None:
            head = ((tl or {}).get("attitude") or {}).get("yaw")

        # Everything past ACQUIRE needs position and heading -- but ONE
        # missing line is a blink, not a failure. Flight 170342 blocked on a
        # single dropped telemetry sample and sat frozen for 80 s while the
        # data came back on 1545 of the next 1615 rows. So: require the gap to
        # persist, and require it to CLEAR before resuming.
        have = (valid_fix(lat, lon) and head is not None and alt is not None)
        if have:
            self.bad_since = None
            if self.good_since is None:
                self.good_since = now
        else:
            self.good_since = None
            if self.bad_since is None:
                self.bad_since = now

        # The rail is the north-south line through wherever we were standing
        # when the throttle was armed. Latch it on the first tick that has a
        # position, which is the arming moment or a fraction after it.
        if self.lat0 is None and valid_fix(lat, lon):
            self.lat0, self.lon0 = lat, lon
            print("[mission] rail set at the arming position")

        r_ = config.RAIL
        if self.state in (self.ACQUIRE, self.RAIL) and not have:
            if now - self.bad_since >= r_["blocked_s"]:
                self.resume_to = self.state
                self._go(self.BLOCKED, now, "no GPS position or heading")
        elif self.state == self.BLOCKED and have:
            if now - self.good_since >= r_["recover_s"]:
                # Resume where we left off. The rail is still locked, so there
                # is nothing to rediscover -- pick it back up.
                back = self.resume_to or self.ACQUIRE
                if back == self.RAIL and self.lat0 is None:
                    back = self.ACQUIRE
                self.prev_north_err = None      # the derivative is stale
                self.prev_ne_t = None
                self._go(back, now, "telemetry is back")

        # ---------------------------------------------------------- ASCEND
        if self.state == self.ASCEND:
            ready_alt = (alt is None or self.alt_target is None
                         or abs(alt - self.alt_target)
                         <= config.ALT_HOLD["deadband_m"])
            gp = ((tl or {}).get("gimbalAttitude") or {}).get("pitch")
            ready_gim = gp is None or abs(gp + self.park_deg) <= config.PARK_TOL_DEG
            if ready_alt and ready_gim and el > 1.0:
                self._go(self.SEARCH, now, "at %.1f m, camera %.0f deg"
                         % (alt or 0.0, gp or 0.0))
            # hold still while climbing: altitude is handled elsewhere
            return dict(yaw_rate=0.0, v_forward=0.0, v_lateral=0.0)

        # ---------------------------------------------------------- SEARCH
        if self.state == self.SEARCH:
            s = config.SEARCH
            if seen:
                self.lock_n += 1
                if self.lock_n >= s["confirm_frames"]:
                    self.lock_n = 0
                    if self.lat0 is None or head is None:
                        self._go(self.BLOCKED, now, "no position to build a "
                                 "rail from")
                        return None
                    # Which side of the line the ball is on, from where the
                    # camera is pointing at the moment it found it.
                    b = head + math.degrees(c.get("ex_raw") or 0.0)
                    self.side = 1.0 if math.sin(math.radians(b)) >= 0 else -1.0
                    self.hold_head = _wrap180(self.rail_bearing
                                              + (90.0 if self.side > 0
                                                 else -90.0))
                    self.prev_north_err = None
                    self.prev_ball_n = None
                    self.ball_vn = self.last_vn = self.d_north = 0.0
                    for _r in (self.r_ball, self.r_nerr, self.r_ex, self.r_ey):
                        _r.reset()
                    self.gim_i = 0.0
                    self._go(self.RAIL, now, "ball found, ball is to the %s"
                             % ("east" if self.side > 0 else "west"))
                    return None
            else:
                self.lock_n = 0
            rate = s["yaw_rate"] * self.search_dir
            self.search_swept += abs(rate) * dt
            if self.search_swept > math.radians(s["sweep_deg"]):
                self.search_swept = 0.0
                self.search_dir *= -1.0
                print("[mission] search: reversing")
            return dict(yaw_rate=rate, v_forward=0.0, v_lateral=0.0)

        # --------------------------------------------------------- ACQUIRE
        if self.state == self.ACQUIRE:
            if not seen:
                if self.lost_since is None:
                    self.lost_since = now
                elif now - self.lost_since > config.SEARCH["lost_s"]:
                    self.lost_since = None
                    self.steady_since = None
                    self._go(self.SEARCH, now, "lost it again")
                return None
            self.lost_since = None
            # Explicit None checks, NOT `or`. A perfectly centred ball has
            # ex_raw == 0.0, which is falsy, so `c.get("ex_raw") or 9` reads
            # a dead-centre ball as 9 radians off and the rail never locks.
            _ex, _ey = c.get("ex_raw"), c.get("ey_raw")
            ok = (_ex is not None and _ey is not None
                  and abs(_ex) < config.RAIL["centred_rad"]
                  and abs(_ey) < config.RAIL["centred_rad"])
            if ok:
                if self.steady_since is None:
                    self.steady_since = now
                elif now - self.steady_since >= config.RAIL["steady_s"]:
                    self.lat0, self.lon0 = lat, lon
                    # which side of the line the ball is on, from the heading
                    # we settled at: looking east means the ball is east.
                    self.side = 1.0 if math.sin(math.radians(head)) >= 0 else -1.0
                    # Perpendicular to a north-south rail is due east or west.
                    # Snap to whichever is nearer the heading we settled at,
                    # so the camera barely moves as the rail engages.
                    self.hold_head = _wrap180(self.rail_bearing
                                              + (90.0 if self.side > 0
                                                 else -90.0))
                    self.prev_north_err = None
                    self.ball_vn = self.last_vn = self.d_north = 0.0
                    for _r in (self.r_ball, self.r_nerr, self.r_ex, self.r_ey):
                        _r.reset()
                    self.prev_ball_n = None
                    self.gim_i = 0.0
                    self._go(self.RAIL, now,
                             "rail locked, ball to the %s"
                             % ("east" if self.side > 0 else "west"))
            else:
                self.steady_since = None
            return None          # plain centring, exactly as before

        # ------------------------------------------------------------ RAIL
        if self.state == self.RAIL:
            r = config.RAIL
            if not seen:
                # Coast, do not stop. Commanding zero the instant the ball
                # leaves frame is self-defeating: the aircraft falls further
                # behind, which keeps the ball out of frame, which keeps it
                # stopped. The simulator showed 102 frames of exactly that.
                # Carry on at the ball's last known speed instead, fading out
                # over lost_s, and only then give up and search. This is the
                # one place a stale estimate is better than nothing -- we know
                # which way the ball was going and roughly how fast.
                if self.lost_since is None:
                    self.lost_since = now
                gone = now - self.lost_since
                if gone > r["lost_s"]:
                    self.lost_since = None
                    self.ball_vn = self.last_vn = 0.0
                    self._go(self.SEARCH, now, "lost the ball")
                    return dict(v_forward=0.0, v_lateral=0.0)
                fade = max(0.0, 1.0 - gone / r["lost_s"])
                v_coast = _clip(self.ball_vn * fade, r["v_along_max"])
                self.last_vn = v_coast
                self.prev_ball_n = None      # the derivative restarts on
                self.prev_north_err = None   # re-acquisition, not across it
                head_err = (_wrap180(self.hold_head + self.lean_deg - head)
                            if head is not None else 0.0)
                yaw = 0.0
                if abs(head_err) > r["head_tol_deg"]:
                    yaw = _clip(r["k_head"] * math.radians(head_err),
                                config.LIMITS["yaw_rate"])
                if head is None:
                    return dict(v_forward=0.0, v_lateral=0.0)
                fwd, lat_v = world_to_body(v_coast, 0.0, head)
                fwd = _clip(fwd, config.LIMITS["v_forward"])
                lat_v = _clip(lat_v, config.LIMITS["v_lateral"])
                return dict(yaw_rate=yaw, v_forward=fwd, v_lateral=lat_v)
            self.lost_since = None

            # A tolerated blink: telemetry is missing but not for long enough
            # to give up. Hold still rather than computing a rail position out
            # of Nones -- and rather than coasting on the last command, which
            # is how a 0.2 s gap turns into two metres of drift.
            if not have:
                return dict(yaw_rate=0.0, v_forward=0.0, v_lateral=0.0)

            dn, de = latlon_to_ne(lat, lon, self.lat0, self.lon0)
            # THE RAIL NEED NOT RUN NORTH-SOUTH. A soccer sideline runs
            # wherever the groundskeeper put it, so the whole loop works in
            # the rail's own frame: `along` down the line, `cross` square to
            # it. With rail_bearing = 0 this is exactly the old north/east
            # and every gain carries over unchanged.
            dn, de = self._to_rail(dn, de)
            # Belt and braces. If the anchor is nonsense the governors below
            # silently disable the axis they are meant to protect, which is a
            # far worse failure than re-anchoring: the aircraft simply stops
            # correcting and nothing says why.
            if abs(dn) > 1000.0 or abs(de) > 1000.0:
                print("\n[mission] rail anchor was bad (%.0f m north, %.0f m "
                      "across) -- re-anchoring here" % (dn, de))
                self.lat0, self.lon0 = lat, lon
                dn = de = 0.0
            self.along_m, self.cross_m = dn, de
            ex = c.get("ex_raw"); ex = 0.0 if ex is None else ex
            ey = c.get("ey_raw"); ey = 0.0 if ey is None else ey

            # --- heading: hold perpendicular, do NOT follow the ball round.
            # Centring the ball horizontally is the along-track loop's job.
            # ---- heading: hold perpendicular. Nothing else.
            # Yaw is not a tracking axis here. Two controllers own the ball:
            # the rail velocity owns left/right, the gimbal owns up/down, and
            # yaw simply keeps the camera square to the line so those two stay
            # independent. Letting yaw lean toward the ball made it a third
            # controller chasing the same error as the rail.
            # ---- INNER LOOP (fast): yaw centres the ball, right now.
            #
            # The camera can rotate an order of magnitude faster than the
            # aircraft can translate, so yaw owns "the ball is in the middle
            # of the frame" and the rail owns "the aircraft is in the right
            # place". They do not fight because they are separated in TIME,
            # not by role: yaw closes in about half a second, the rail in
            # about twelve. That 20:1 ratio is what makes this a cascade and
            # not the "lean" hack that was tried and removed.
            #
            # Nothing unwinds the lean explicitly. It does not need to --
            # north_err below is built from the ball's bearing off
            # PERPENDICULAR, which includes the lean, so flying north_err to
            # zero flies the lean to zero as a consequence. One error, two
            # actuators, different speeds.
            self.lean_deg = _wrap180(head - self.hold_head)
            if r["yaw_track"] and self.state == self.RAIL and seen:
                # ex comes from the detector at ~10 Hz, so this needs the
                # same treatment, just with a shorter time constant.
                self.d_ex = self.r_ex.update(ex, now)
                self.prev_ex = ex
                # ANTICIPATION. The aircraft sliding along the rail changes
                # the bearing to the ball all by itself, and until now yaw
                # only found that out by watching the ball drift off centre
                # and reacting -- a feedback path through the camera, with
                # every bit of the latency that has been oscillating.
                #
                # It does not need to watch. The rate is exact geometry.
                # north_err is the ball's offset up the rail, so it changes
                # at (ball speed - our speed), and north_err = -R sin(lean)
                # side gives
                #     dlean/dt = (v_n - ball_vn) / (R cos(lean) side).
                # The RELATIVE term is the whole point: pacing a ball at its
                # own speed holds the bearing constant and needs no yaw at
                # all. Using our speed alone commanded 0.29 rad/s of yaw for
                # a bearing that was not moving, and drove the frame error
                # to 8.8 deg in the simulator.
                # Command that rate outright and the aircraft's own motion
                # stops being a disturbance to the yaw loop at all. Yaw is
                # then left doing only what it should: correcting for the
                # BALL moving. This is feedforward, so it adds no phase and
                # cannot oscillate.
                # ...but ONLY when the aircraft is actually translating.
                #
                # Flight 143849 was a --yaw-only bench: the rail was off, the
                # aircraft was stationary, the ball was stationary, and the
                # nose still oscillated +/-10 deg with a 17 s period. The
                # anticipation did it. ball_vn is estimated from
                # dn + north_err, and north_err = -R sin(lean) -- so with the
                # aircraft parked, ANY yaw motion looks exactly like the ball
                # moving. That estimate went into the feedforward, which
                # moved yaw, which moved the estimate. A closed loop with a
                # 0.8 s lag in it, oscillating at the period you would
                # predict.
                #
                # Same shape as the k_ff bug that slammed the sticks weeks
                # ago: a feedforward term whose input is contaminated by the
                # thing it drives. Feedforward is only safe when its input
                # is independent of its output. Here that means: no
                # translation, no anticipation, and no ball-speed term in it
                # either, because ball_vn is not trustworthy while the nose
                # is what is moving.
                ff = 0.0
                if r["yaw_ff"] and not r["yaw_only"] \
                        and abs(self.last_vn) > r["yaw_ff_min_v"]:
                    cl = math.cos(math.radians(self.lean_deg))
                    if abs(cl) > 0.2 and self.range_m > 1.0:
                        ff = _clip(self.last_vn
                                   / (self.range_m * cl * self.side),
                                   r["yaw_ff_max"])
                if abs(ex) < r["yaw_dead_rad"] and abs(ff) < 1e-3:
                    yaw = 0.0
                else:
                    yaw = _clip(r["k_yaw"] * (ex + r["lead_yaw_ex_s"] * self.d_ex)
                                + ff,
                                min(r["yaw_rate_max"], config.LIMITS["yaw_rate"]))
                # Leash. Flight 135420 showed why blocking is not enough.
                # SEARCH handed over to RAIL with the aircraft pointing 158
                # deg -- 68 deg off perpendicular, already outside the leash.
                # The old leash only refused to make the lean WORSE, so
                # nothing ever brought it back: yaw stayed busy chasing ex,
                # the nose stayed 68 deg off, the ball fell out of frame,
                # and the run died in HOLD with north_err frozen at 3.99 m.
                # Outside the leash, squaring up is the only job.
                lim = r["max_lean_deg"]
                self.yaw_saturated = abs(self.lean_deg) >= lim
                if self.yaw_saturated:
                    yaw = _clip(r["k_head"] * math.radians(-self.lean_deg),
                                config.LIMITS["yaw_rate"])
            else:
                # ball not in sight, or yaw tracking switched off: square up
                # to the line and hold, so a lost ball never leaves the
                # aircraft parked at an angle.
                self.prev_ex = None
                self.d_ex = 0.0
                self.r_ex.reset()
                self.yaw_saturated = False
                head_err = -self.lean_deg
                yaw = 0.0
                if abs(head_err) > r["head_tol_deg"]:
                    yaw = _clip(r["k_head"] * math.radians(head_err),
                                config.LIMITS["yaw_rate"])

            # ---- X AXIS: the ball's horizontal position in frame, driven to
            # zero by moving along the rail. Nothing else.
            #
            # This used to be computed as R*cos(heading + ex) -- the ball's
            # northing, the long way round, through altitude, depression angle
            # AND heading. With the heading square to the line that is exactly
            # -R*sin(ex): the same number, built from three noisy inputs
            # instead of one. ex is what we are actually trying to zero, it
            # comes straight from the detector, and it is still valid when the
            # geometry is not.
            #
            # R only converts the angle into metres so the gain means
            # something physical. If the triangle is unusable, fall back to a
            # nominal range rather than dropping the axis entirely -- a
            # slightly wrong gain beats no control.
            theta = c.get("theta_smooth_deg")
            if theta and not math.isnan(theta) and theta > r["min_theta_deg"] \
                    and alt is not None:
                R = alt / math.tan(math.radians(theta))
            else:
                R = r["nominal_range_m"]
            # The ball's bearing measured off PERPENDICULAR, not off the
            # nose. With yaw locked square these are the same thing and this
            # reduces to the old -R*sin(ex). With yaw free they are not, and
            # using ex alone would let the aircraft sit still while the
            # camera stared sideways at a ball 5 m up the rail.
            # WHICH ANGLE THE RAIL IS ALLOWED TO SEE.
            #
            # With yaw locked square, ex IS the bearing off perpendicular and
            # the rail drives it directly. With yaw free that is no longer
            # true, and flight 133328 is what happens if you get this wrong.
            # I fed the rail `ex + lean` -- the true bearing -- and the two
            # loops limit-cycled at about 0.4 Hz: ex swinging +37 to -21 deg,
            # lean +17 to -31, the translation command slamming -2.3 to +2.5
            # m/s. It never settled once in 23 seconds.
            #
            # My separation arithmetic was simply wrong. I argued the outer
            # loop ran at k_along / R = 0.086 rad/s against an inner loop at
            # 2.0, so 20:1. But the rail's command is k_along * R * sin(angle)
            # and it closes the angle at (k_along * R) / R -- the R cancels.
            # The outer loop was running at 0.6 rad/s against 2.0. That is
            # 3:1, and with a third of a second of latency in the chain, 3:1
            # limit-cycles every time.
            #
            # The fix is structural, not a gain. The inner loop owns ex; the
            # outer loop must NOT see it, or both are chasing the same fast
            # signal and there is no cascade at all. So the rail sees the
            # LEAN alone, low-passed to a couple of seconds. Once yaw has
            # centred the ball, lean is the whole bearing, so this is exact
            # in steady state -- and during a transient the rail simply
            # ignores the part of the error that yaw is already handling.
            # ATTEMPT 2 (flight 134355) ALSO SWAYED, and the low-pass I
            # added is why. A filter inside a feedback path is not
            # decoupling -- it is delay. The outer loop's feedback already
            # runs THROUGH the yaw loop (rail moves -> bearing changes ->
            # yaw follows -> lean changes -> rail sees it), so it carried
            # the yaw time constant plus control latency, about 1.2 s. I
            # then added 2.5 s of filter on top and drove the total lag to
            # ~3.7 s against a 1.67 s time constant. It went from a 0.4 Hz
            # cycle to a 10 s one: slower, still a cycle, and now sluggish
            # too. The along-track position swung 1.7 -> 6.6 -> 3.0 m.
            #
            # So: no filter. Separate the loops by GAIN, which costs no
            # phase. k_along_yaw gives the outer loop a ~6 s time constant
            # against ~1.2 s of real lag -- 5:1, measured against the lag
            # that is actually there rather than the one I wished for.
            bearing_off = math.radians(self.lean_deg) if (r["yaw_track"] and seen) else ex
            self.range_m = R           # for next tick's yaw feedforward
            self.north_err = -R * math.sin(bearing_off) * self.side

            # These two are built from GPS and heading, which arrive at
            # 2 Hz. They MUST be differentiated on their own sample times,
            # not on the loop's dt -- see Rate above.
            self.d_north = self.r_nerr.update(self.north_err, now)
            self.ball_vn_slow = self.r_ball.update(dn + self.north_err, now)

            # ---- HOW FAST IS THE BALL, RIGHT NOW?
            #
            # The GPS answer above is a second late. GPS and heading arrive
            # at 2 Hz and need 0.8 s of filtering to be usable, and a kick is
            # over in 0.3 s -- flight 162610 had the aircraft still winding
            # up to 0.71 m/s while the ball had already stopped, against a
            # ball that peaked at 10.3 m/s.
            #
            # The camera knows sooner. The ball's bearing is (lean + ex), so
            #     ball_vn = v_n - R cos(lean + ex) (dlean/dt + d_ex) side
            # and every term on the right is available NOW: v_n and the yaw
            # rate are what we just commanded, d_ex comes off the detector at
            # 10 Hz. That is a ~150 ms estimate instead of a ~1 s one.
            #
            # It is also self-cancelling, which is what makes it safe after
            # two feedforward bugs: when YAW rotates at w, the ball sweeps
            # across frame at exactly -w, so (yaw + d_ex) goes to zero and
            # the aircraft is not fooled into thinking the ball moved. Only
            # real ball motion survives.
            fast = None
            if seen and self.range_m > 1.0:
                cb = math.cos(math.radians(self.lean_deg) + ex)
                fast = (self.last_vn
                        - self.range_m * cb
                        * (self.last_yaw + self.d_ex) * self.side)
                if abs(fast) > r["ball_v_max"]:
                    fast = None
            if fast is None:
                self.ball_vn = self.ball_vn_slow
            else:
                a = min(1.0, dt / max(dt, r["ball_v_fast_tau"]))
                self.ball_vn += a * (fast - self.ball_vn)
            self.prev_north_err = self.north_err
            self.prev_ball_n = dn + self.north_err

            # With yaw active the outer loop is deliberately slow and the
            # feedforward terms come off. Both the lead and the ball-speed
            # feedforward are derivatives of north_err, and north_err is now
            # built from the LEAN -- so they measure the aircraft's own
            # yawing, not the ball's motion, and feeding that back at gain
            # 0.8 was inflating the command by 1.4x on flight 134355.
            # Feedforward exists to keep up in real time; that is yaw's job
            # now, not the rail's.
            if r["yaw_track"] and seen:
                # Feedforward stays. It is NOT in the feedback loop -- it
                # adds no phase and cannot oscillate -- and without it a
                # 0.17 gain leaves the aircraft trailing a walking ball by
                # metres, which shows up as a lean that never comes back to
                # square. What comes off is the LEAD term: it is in the
                # loop, and its input is a derivative of a signal now built
                # from the lean, so it mostly measures the aircraft's own
                # yawing. Feedforward closes the pacing gap; the slow gain
                # keeps the loop stable. Those are different jobs.
                # UNWIND WHEN IT IS QUIET. Gain separation alone assumes I
                # have measured the lag correctly, and I have now been wrong
                # about that twice. This does not depend on getting the
                # number right: while the ball is moving, the correction
                # term is throttled right down and the aircraft simply
                # PACES on feedforward, with yaw holding the framing --
                # during which there is nothing for the two loops to fight
                # over. The lean unwinds when you stop, which is when the
                # dynamics that were oscillating are not present at all.
                #
                # It also matches the shot. A lean while you are dribbling
                # is a camera pointing slightly ahead of square; a lean once
                # you have stopped is the thing that looks wrong. Fix the
                # second, tolerate the first.
                # ...and do not translate to fix a rotation. With the nose
                # 68 deg off, north_err reads -R*sin(68) = about -5 m and the
                # rail sets off to fly five metres sideways to correct what
                # is actually a heading error. Hold still and let yaw square
                # up first; the geometry is not valid until it has.
                if r["yaw_only"]:
                    # YAW-ONLY BENCH. The aircraft holds its along-rail
                    # station and does nothing but point. This is the only
                    # way to measure the inner loop honestly: with the rail
                    # running, every yaw step response is contaminated by
                    # the aircraft translating underneath it, and a settle
                    # time measured that way belongs to neither loop.
                    # Cross-track station-keeping stays on so it does not
                    # drift off the line while we watch.
                    self.unwind_frac = 0.0
                    v_n = 0.0
                elif self.yaw_saturated:
                    self.unwind_frac = 0.0
                    v_n = 0.0
                else:
                    # THE RAIL WAITS UNTIL THE BALL IS ACTUALLY CENTRED.
                    #
                    # Gating on "the ball is still" was the wrong test. What
                    # matters is whether the INNER LOOP HAS FINISHED. Until
                    # the ball is centred, lean is not the bearing to the
                    # ball -- it is the bearing plus whatever yaw has not
                    # caught up on yet -- so unwinding it is unwinding a
                    # number that does not mean anything. That is what the
                    # rail was chasing on every swaying flight.
                    #
                    # So: centre first, then unwind. The gate ramps in over
                    # settle_s once ex has been inside centred_rad
                    # continuously, and drops out at once if it is not.
                    # A HARD THRESHOLD HERE LOCKED THE RAIL SHUT FOR A WHOLE
                    # FLIGHT. The gate demanded |ex| <= 5.0 deg. The inner
                    # loop's real steady state is 5-7 deg -- that is what
                    # 10 Hz vision through a third of a second of latency
                    # settles to, and it is perfectly good framing. So the
                    # gate sat at 0.00 from t=6 s to the end of flight
                    # 143xxx, the rail never ran at all, and the aircraft
                    # held a 17 deg lean and a 2 m offset for half a minute
                    # while I blamed the gains.
                    #
                    # Never gate a slow loop on a threshold the fast loop
                    # cannot reliably beat. This ramps instead: full
                    # authority inside gate_full_rad, fading to nothing at
                    # gate_zero_rad, so the rail always has SOME authority
                    # and can never be locked out by a few degrees.
                    a_ex = abs(ex)
                    span = max(1e-6, r["gate_zero_rad"] - r["gate_full_rad"])
                    near = min(1.0, max(0.0,
                                        (r["gate_zero_rad"] - a_ex) / span))
                    # ...but the gate exists to stop the rail unwinding a
                    # LEAN before yaw has finished. A ball that is genuinely
                    # moving is not that case, and flight 162610 showed the
                    # gate slamming to 0.00 on every kick and staying there
                    # for the whole chase -- switching the rail off at the
                    # exact moment it was needed. So a moving ball overrides
                    # it: past chase_v_ms the rail runs at full authority no
                    # matter where the ball sits in frame.
                    chase = min(1.0, abs(self.ball_vn) / r["chase_v_ms"])
                    near = max(near, chase)
                    if near > 0.0:
                        if self.centred_since is None:
                            self.centred_since = now
                        held = now - self.centred_since
                        self.unwind_frac = near * min(
                            1.0, held / r["unwind_ramp_s"])
                    else:
                        self.centred_since = None
                        self.unwind_frac = 0.0
                    v_n = _clip(r["k_along_yaw"] * self.unwind_frac
                                * self.north_err
                                + r["k_ff"] * self.ball_vn,
                                r["v_along_max"])
                    # SOFT DEAD-ZONE, so the loop has a rest state.
                    #
                    # Flight 161615 framed the ball beautifully -- 1.7 deg
                    # off centre -- and never once stopped moving. Through
                    # every still stretch the aircraft crept at 0.11-0.18
                    # m/s and slid a metre back and forth, for ever.
                    #
                    # north_err is -R sin(lean), so at a 7 m stand-off the
                    # 3 deg of heading wander a Mini 3 shows in a hover
                    # reads as 0.37 m of along-track error. Times 0.35 that
                    # is a 0.13 m/s command out of pure noise, which is the
                    # creep speed in the log to two decimal places. The
                    # loop was tracking a signal that was not there.
                    #
                    # This SUBTRACTS the threshold rather than zeroing
                    # below it, so the command stays continuous -- no step
                    # at the edge, which is what made the old position
                    # deadband bang between its limits. Below the noise
                    # floor the aircraft simply rests.
                    dz = r["v_dead_ms"]
                    if dz > 0.0:
                        v_n = math.copysign(max(0.0, abs(v_n) - dz), v_n)
            else:
                v_n = _clip(r["k_along"] * (self.north_err
                                            + r["lead_along_s"] * self.d_north)
                            + r["k_ff"] * self.ball_vn, r["v_along_max"])
            if dt > 0:
                step = r["v_along_slew"] * dt
                v_n = max(self.last_vn - step, min(self.last_vn + step, v_n))
            self.last_vn = v_n

            # Governor: never wander further than this from the arming point.
            if (dn > r["max_along_m"] and v_n > 0) or \
               (dn < -r["max_along_m"] and v_n < 0):
                v_n = 0.0

            # ---- Y AXIS: the ball's vertical position in frame, driven to
            # zero by tilting the camera. Nothing else.
            #
            # Integral, because a proportional gimbal law mathematically
            # cannot finish: commanding pitch = park + k*ey changes ey itself
            # and settles at (theta - park)/(1 + k). The lead term is this
            # axis's damping, matching the one on X -- an integrator with 1.3 s
            # of loop delay and no damping is how the camera ended up sweeping
            # its whole range on flight 171549.
            self.d_ey = self.r_ey.update(ey, now)
            self.prev_ey = ey
            ey_lead = ey + r["lead_gim_s"] * self.d_ey
            self.gim_i += r["k_gim_i"] * math.degrees(ey_lead) * dt
            lim = r["gim_range_deg"]
            self.gim_saturated = abs(self.gim_i) >= lim
            self.gim_i = min(lim, max(-lim, self.gim_i))   # anti-windup
            self.gimbal_want = -(self.park_deg + self.gim_i)

            # ---- THE LINE IS FIXED AT THE ARMING POSITION.
            #
            # One axis of freedom, and it is the north-south line through
            # wherever the aircraft was when you armed. Nothing moves that
            # line -- not a settling phase, not a slow creep, nothing. It is
            # the point of the shot.
            #
            # This deliberately gives up the stand-off regulation that flew
            # on 164147/164809. The consequence is real and worth stating:
            # if the ball is dribbled toward or away from the line, the
            # stand-off changes and the CAMERA alone absorbs it, across its
            # +/- gim_range_deg of travel. At 4 m altitude that covers a ball
            # roughly 4 to 15 m out. Outside that band the ball slides out of
            # frame vertically and there is nothing to be done about it from
            # a fixed line -- that is the geometry of a rail, not a bug.
            v_e = _clip(-r["k_cross"] * de, r["v_cross_max"])
            if (de > r["max_cross_m"] and v_e > 0) or \
               (de < -r["max_cross_m"] and v_e < 0):
                v_e = 0.0

            # v_n / v_e are along-rail and cross-rail; rotate them back
            # into true north/east before the body transform.
            w_n, w_e = self._from_rail(v_n, v_e)
            fwd, lat_v = world_to_body(w_n, w_e, head)
            # Clip in the BODY frame, against the same limits every other mode
            # respects. With the heading locked perpendicular, along-track
            # motion is pure sideways strafe, so v_along_max (4.5) was quietly
            # asking for nearly twice LIMITS["v_lateral"] (2.5) on the axis it
            # actually comes out of.
            fwd = _clip(fwd, config.LIMITS["v_forward"])
            lat_v = _clip(lat_v, config.LIMITS["v_lateral"])
            self.last_yaw = yaw
            return dict(yaw_rate=yaw, v_forward=fwd, v_lateral=lat_v)

        # --------------------------------------------------------- BLOCKED
        return dict(yaw_rate=0.0, v_forward=0.0, v_lateral=0.0)

    # ------------------------------------------------------------------
    def _to_rail(self, dn, de):
        """North/east metres -> along-rail / cross-rail metres."""
        b = math.radians(self.rail_bearing)
        c, sn = math.cos(b), math.sin(b)
        return (dn * c + de * sn, -dn * sn + de * c)

    def _from_rail(self, v_along, v_cross):
        """Along-rail / cross-rail -> north/east."""
        b = math.radians(self.rail_bearing)
        c, sn = math.cos(b), math.sin(b)
        return (v_along * c - v_cross * sn, v_along * sn + v_cross * c)

    def hud(self):
        if self.state == self.RAIL:
            return ("rail   along %+.1f  off %+.1f  ball %+.1f m N @ %+.1f m/s"
                    "  gim %.1f  %s%s"
                    % (self.along_m, self.cross_m, self.north_err,
                       self.ball_vn, self.gimbal_want or 0.0,
                       "lean%+.0f%s" % (self.lean_deg,
                                        "*" if self.unwind_frac > 0.6 else ""),
                       ("  GIMLIM" if self.gim_saturated else "")
                       + ("  YAWLIM" if self.yaw_saturated else "")))
        if self.state == self.SEARCH:
            return "rail   SEARCH  swept %.0f deg" % math.degrees(self.search_swept)
        return "rail   %s%s" % (self.state, ("  " + self.note) if self.note else "")
