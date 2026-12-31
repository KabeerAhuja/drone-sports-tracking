"""The control law, in one place.

Both the offline replay and the live loop import THIS. That is the point:
gains you tune by watching an overlay video are the same gains that fly.
"""
import math
import time
import config
import geometry


class Controller:
    """Image-space centring. Feed it measurements, get commands.

    Causal by construction - no filter here ever looks at a future frame,
    because the live version can't.
    """

    def __init__(self, shot="side", gains=None, limits=None,
                 width=None, height=None, vertical_mode=None, d_scale=None):
        """width/height are the ACTUAL pixel size of the frames you will feed
        in. They must match, because every error here is a bearing in radians
        and the pixels-to-radians conversion is the focal length in pixels.
        Feed 1280x720 frames to a controller built for 1920x1080 and every
        gain is silently 1.5x too small."""
        self.shot_name = shot
        self.shot = config.SHOTS[shot]
        self.vmode = vertical_mode or config.VERTICAL_MODE
        self.g = dict(gains or config.GAINS)
        self.lim = dict(limits or config.LIMITS)
        self.W = float(width or config.PROC_W)
        self.H = float(height or config.PROC_H)
        self.f_px = config.focal_px(self.W)
        self.d_scale = config.D_SCALE if d_scale is None else float(d_scale)
        self.gim_deg = 0.0        # accumulated gimbal pitch command, degrees
        self.rng_f = None         # low-passed range, only used in gimbal mode
        self.scale_est = geometry.ScaleEstimator()
        self.gim_stuck_s = 0.0    # how long the gimbal has been pinned and wrong
        self.theta_f = None       # low-passed depression angle to the ball
        self.alt_target = None    # metres; None = do not touch the throttle
        self.alt_prev = None      # for the climb-rate estimate
        self.alt_t = None
        self.alt_rate = 0.0
        self.tele_age = 0.0       # live.py keeps this current
        self.alt_engaged = False  # are we currently correcting altitude
        self.cx0 = self.W / 2.0
        self.cy0 = self.H / 2.0
        self.reset()

    def reset(self):
        self.ex = self.ey = None
        self.dex = self.dey = 0.0
        self.yaw_slow = 0.0
        self.t_last = None
        self.t_seen = None

    def alt_command(self, alt_m):
        """Vertical stick, m/s, to hold self.alt_target. Independent of the
        ball entirely: it is driven by telemetry, so a lost lock or a stale
        picture must not stop the aircraft holding its height.

        Returns 0.0 whenever it cannot be sure -- no target, no telemetry, or
        a command that would push through the floor or ceiling.
        """
        if self.alt_target is None or alt_m is None:
            self.alt_prev = None
            return 0.0
        a = config.ALT_HOLD
        # Stale altitude is worse than no altitude. Acting on a frozen reading
        # is how a loop ends up commanding full climb at a height it passed
        # two seconds ago.
        if self.tele_age > a["max_tele_age"]:
            self.alt_prev = None       # the next rate estimate starts fresh
            return 0.0

        # Measure how fast we are already climbing, from telemetry.
        now = time.monotonic()
        if self.alt_prev is not None and self.alt_t is not None:
            dt = now - self.alt_t
            if dt > 0.01:
                raw = (alt_m - self.alt_prev) / dt
                if abs(raw) < 5.0:            # a jump that big is a GPS glitch
                    self.alt_rate += a["rate_lp"] * (raw - self.alt_rate)
                self.alt_prev, self.alt_t = alt_m, now
        else:
            self.alt_prev, self.alt_t = alt_m, now

        err = alt_m - self.alt_target          # positive = too high
        # Schmitt trigger: engage only on a real excursion, release as soon as
        # we are close, and command NOTHING in between. The aircraft's own
        # altitude hold is better than this loop; the job here is to correct
        # drift, not to fly it.
        if self.alt_engaged:
            if abs(err) <= a["release_m"]:
                self.alt_engaged = False
                return 0.0
        else:
            if abs(err) < a["engage_m"]:
                return 0.0
            self.alt_engaged = True
        cap = a["max_rate_ms"] if config.VERTICAL_MEASURED else a["unsure_rate"]
        v = _clip(-self.g["k_alt"] * err - a["k_rate"] * self.alt_rate,
                  min(cap, self.lim["v_vertical"]))
        # Hard floor and ceiling. These are governors, not gains: they sit
        # after the control law and nothing can talk them out of it.
        if v < 0 and alt_m <= a["min_alt_m"]:
            return 0.0
        if v > 0 and alt_m >= a["max_alt_m"]:
            return 0.0
        return v

    def step(self, t, cx=None, cy=None, diameter=None,
             alt_m=None, gimbal_pitch_deg=None):
        """One tick. Pass cx=None when the ball was not found this frame.

        alt_m and gimbal_pitch_deg come from telemetry and are optional.
        Given both, the controller can work out the depression angle to the
        ball and get a slant range out of the triangle -- which is smoother
        than the one from the ball's diameter and needs no calibration. See
        geometry.py.
        """
        seen = cx is not None
        dt = (t - self.t_last) if self.t_last is not None else 1.0 / config.CONTROL_HZ
        dt = max(min(dt, 0.5), 1e-3)
        self.t_last = t

        # how stale is the lock, measured BEFORE this frame updates it
        age_pre = (t - self.t_seen) if self.t_seen is not None else 1e9

        if seen:
            ex = (cx - self.cx0) / self.f_px          # rad, right positive
            ey = (cy - self.cy0) / self.f_px          # rad, down positive
            if self.ex is None or age_pre > config.LOSS_HOLD_S:
                # Re-acquisition after a real loss is a NEW lock, not a
                # correction to the old one. Blending into a stale estimate
                # here is what produces the lurch when the ball comes back
                # into frame after the drone has been looking at empty grass.
                self.ex, self.ey = ex, ey
                self.dex = self.dey = 0.0
                self.yaw_slow = ex
            else:
                nx = self.ex + 0.35 * (ex - self.ex)
                ny = self.ey + 0.35 * (ey - self.ey)
                self.dex += 0.25 * ((nx - self.ex) / dt - self.dex)
                self.dey += 0.25 * ((ny - self.ey) / dt - self.dey)
                self.ex, self.ey = nx, ny
            self.t_seen = t
            rng = config.range_from_diameter(diameter, self.W, self.d_scale) \
                if diameter else float("nan")
        else:
            # Coast on the last rate, but only for as long as coasting is
            # believable. Left unbounded this integrates to tens of radians
            # during a long dropout -- clip B spent 24 s looking at empty
            # grass and came back with a 250 deg bearing error.
            if self.ex is not None and age_pre < config.LOSS_HOLD_S:
                self.ex += self.dex * dt
                self.ey += self.dey * dt
                self.ex = _clip(self.ex, config.MAX_BEARING_RAD)
                self.ey = _clip(self.ey, config.MAX_BEARING_RAD)
            else:
                self.dex = self.dey = 0.0
            rng = float("nan")

        age = (t - self.t_seen) if self.t_seen is not None else 999.0

        if self.ex is None:
            state, fade = "NO_LOCK", 0.0
        elif seen:
            state, fade = "TRACKING", 1.0
        elif age < config.LOSS_HOLD_S:
            state, fade = "COASTING", max(0.0, 1.0 - age / config.LOSS_HOLD_S)
        else:
            state, fade = "HOLD", 0.0

        if self.ex is None:
            return dict(state=state, age_s=age, range_m=rng, ex=0.0, ey=0.0,
                        yaw_rate=0.0, v_forward=0.0, v_lateral=0.0,
                        # altitude hold is telemetry-driven, so it keeps
                        # working even with no ball and no picture at all
                        v_vertical=self.alt_command(alt_m),
                        gimbal_delta_deg=0.0, gimbal_deg=self.gim_deg,
                        gimbal_stuck_s=self.gim_stuck_s,
                        theta_deg=float("nan"),
                        theta_smooth_deg=(float("nan") if self.theta_f is None
                                          else self.theta_f),
                        range_geom_m=float("nan"), ground_m=float("nan"),
                        mode=self.vmode)

        # predict through the measured lag. this one line buys more stability
        # than any amount of gain tuning - do not delete it
        px = _clip(self.dex * config.LEAD_YAW_S,  config.PRED_MAX_RAD)
        py = _clip(self.dey * config.LEAD_VERT_S, config.PRED_MAX_RAD)
        exp = _clip(self.ex + px, config.MAX_BEARING_RAD)
        eyp = _clip(self.ey + py, config.MAX_BEARING_RAD)

        # ---- geometry from telemetry, if we have it -----------------------
        # Valid in every mode, including the default fixed-gimbal one, where
        # gimbal_pitch is simply the constant you set on the ground.
        gp = gimbal_pitch_deg
        if gp is None:
            gp = self.gim_deg if self.vmode != "forward" else \
                 -abs(self.shot["camera_pitch_deg"])
        alt = None if alt_m is None else (alt_m - config.GEOM["alt_offset_m"])
        theta = geometry.ball_depression_deg(gp, eyp)
        # Low-pass it in EVERY mode. theta is built from the ball's position in
        # frame, so a 20 px detection wobbling by 5 px moves it half a degree
        # frame to frame. That is measurement noise, not the aircraft moving,
        # and a readout that flickers by a degree is unreadable -- you cannot
        # tell whether you are flying the shot or not. The filtered value is
        # what gets displayed; the raw one still drives nothing.
        if not math.isnan(theta):
            self.theta_f = theta if self.theta_f is None else \
                self.theta_f + 0.08 * (theta - self.theta_f)
        rng_geom = geometry.range_from_geometry(alt, theta)
        gnd = geometry.ground_distance(alt, theta)
        if not math.isnan(rng_geom) and not math.isnan(rng):
            # rng here already has D_SCALE applied; undo it to get the raw
            # pinhole number the estimator wants
            self.scale_est.update(rng_geom, rng * self.d_scale)

        # yaw takes the slow part of the bearing, lateral the fast residual.
        # a gain on both halves of the same error makes them fight each other.
        self.yaw_slow += 0.10 * (exp - self.yaw_slow)
        yaw_rate = _clip(self.g["k_yaw"] * _dead(self.yaw_slow), self.lim["yaw_rate"])
        v_lat    = _clip(self.g["k_lateral"] * _dead(exp - self.yaw_slow),
                         self.lim["v_lateral"])
        # Vertical half of the picture. Exactly one of these owns it -- see
        # config.VERTICAL_MODE for why they cannot both.
        gim_delta = 0.0
        if self.vmode in ("gimbal", "angle"):
            # Gimbal centres the ball; forward/back holds a stand-off range.
            g = config.GIMBAL
            want = -g["k_pitch"] * math.degrees(eyp)     # ball low -> tilt down
            if abs(want) < g["deadband_deg"]:
                want = 0.0
            gim_delta = _clip(want, g["max_rate_dps"] * dt)
            new_deg = min(g["max_deg"], max(g["min_deg"], self.gim_deg + gim_delta))
            gim_delta = new_deg - self.gim_deg
            self.gim_deg = new_deg

            # A gimbal pinned at a mechanical limit while the ball is still
            # badly off-centre means the loop is open: the command is being
            # rejected, the camera is obstructed, or the sign is inverted.
            # Winding the integrator into the endstop hides all three.
            at_limit = new_deg <= g["min_deg"] + 0.5 or new_deg >= g["max_deg"] - 0.5
            if at_limit and abs(math.degrees(eyp)) > 2 * g["deadband_deg"]:
                self.gim_stuck_s += dt
            else:
                self.gim_stuck_s = 0.0

            if self.vmode == "angle":
                # Hold a constant depression angle instead of a constant
                # range. The gimbal (fast inner loop) centres the ball; this
                # (slow outer loop) moves the aircraft until the angle the
                # gimbal settles at is the angle you asked for. Range never
                # enters the loop, so a bad ball diameter cannot command
                # anything -- which is the failure the range version had.
                if math.isnan(theta):
                    v_fwd = 0.0
                else:
                    if alt is None or alt < config.GEOM["min_alt_m"]:
                        v_fwd = 0.0            # triangle not trustworthy yet
                    elif self.gim_stuck_s > 1.0 or self.theta_f > 80.0:
                        # The angle is only a measurement while the gimbal is
                        # actually tracking. Pinned at an endstop, or pointing
                        # near straight down, theta stops meaning what the
                        # loop thinks it means -- so stop flying on it.
                        v_fwd, state = 0.0, "GEOM_LOST"
                    else:
                        want = config.HOLD_ANGLE_DEG[self.shot_name]
                        err = _dead(self.theta_f - want,
                                    config.GEOM["angle_deadband_deg"])
                        v_fwd = _clip(-config.GEOM["k_angle"] * err,
                                      min(config.GEOM["v_fwd_max"],
                                          self.lim["v_forward"]))
            elif math.isnan(rng):
                v_fwd = 0.0
            else:
                # Low-pass AND rate-limit the range. The low-pass alone is not
                # enough: one bad diameter can drag the filter far enough to
                # command metres per second toward the subject. The rate limit
                # is the physical one -- nothing in this scene can change the
                # slant range faster than MAX_RANGE_RATE_MS.
                if self.rng_f is None:
                    self.rng_f = rng
                else:
                    step = _clip(0.15 * (rng - self.rng_f),
                                 config.MAX_RANGE_RATE_MS * dt)
                    self.rng_f += step
                hold = config.RANGE_HOLD[self.shot_name]
                err = _dead(self.rng_f - hold, config.RANGE_DEADBAND_M)
                v_fwd = _clip(config.K_RANGE * err,
                              min(config.V_FWD_GIMBAL, self.lim["v_forward"]))
        else:
            # "forward" mode: the camera is fixed, so vertical centring IS a
            # stand-off distance loop. Ball low in frame = too close = back off.
            v_fwd = _clip(-self.g["k_forward"] * _dead(eyp, config.DEADBAND_VERT),
                          min(config.V_FWD_FORWARD_MAX, self.lim["v_forward"]))

        # FRONT SHOT floor: never close inside this, whatever the tracker says.
        # this is a governor, not a gain. it sits after the control law.
        if self.shot["along_offset_m"] > 0 and not math.isnan(rng):
            if rng < self.lim["min_range_m"] and v_fwd > 0:
                v_fwd, state = 0.0, "MIN_RANGE"

        return dict(state=state, age_s=age, range_m=rng, ex=exp, ey=eyp,
                    # the RAW measured errors, not the ones predicted forward.
                    # the auto-tuner has to score what actually happened.
                    ex_raw=self.ex, ey_raw=self.ey,
                    yaw_rate=yaw_rate * fade,
                    v_forward=v_fwd * fade,
                    v_lateral=v_lat * fade,
                    v_vertical=self.alt_command(alt_m),
                    gimbal_delta_deg=gim_delta * fade,
                    gimbal_deg=self.gim_deg,
                    gimbal_stuck_s=self.gim_stuck_s,
                    theta_deg=theta,
                    theta_smooth_deg=(float("nan") if self.theta_f is None
                                      else self.theta_f),
                    range_geom_m=rng_geom, ground_m=gnd,
                    mode=self.vmode)


def _clip(v, lim):
    return float(max(-lim, min(lim, v)))


def _dead(v, db=None):
    db = config.DEADBAND if db is None else db
    return 0.0 if abs(v) <= db else v - math.copysign(db, v)
