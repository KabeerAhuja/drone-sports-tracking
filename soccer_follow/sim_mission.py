"""Fly the mission sequence against a simulated aircraft and a moving ball.

No drone, no video, no network. A simple kinematic model: the aircraft goes
where the velocity commands tell it, the ball is dribbled up and down a line,
and the camera sees whatever is within its field of view. Enough to answer the
questions that matter before the real thing leaves the ground:

  * does ASCEND -> SEARCH -> ACQUIRE -> RAIL actually run through?
  * does the search sweep find a ball that is off to one side?
  * once on the rail, does it pace a ball being dribbled north and south?
  * does it stay on the line, and inside the along-track governor?
  * are the sign conventions right -- because getting the cross-track sign
    backwards means it walks away from the ball, and finding that out at the
    field costs a battery

    python3 sim_mission.py
    python3 sim_mission.py --ball-speed 3.0 --verbose
"""
import argparse
import math

import config
import mission

R_EARTH = 6378137.0
LAT0, LON0 = 40.0, -100.0             # arbitrary origin; only offsets matter


def ne_to_latlon(n, e):
    lat = LAT0 + math.degrees(n / R_EARTH)
    lon = LON0 + math.degrees(e / (R_EARTH * math.cos(math.radians(LAT0))))
    return lat, lon


class Sim:
    """Aircraft: velocity in, position out. Ball: dribbled along north."""

    def __init__(self, ball_e=10.0, ball_speed=2.0, start_alt=1.0, weave=0.0):
        self.n = self.e = 0.0
        self.alt = start_alt
        self.head = 0.0                 # degrees, 0 = north
        self.ball_n = 0.0
        self.ball_e = ball_e            # ball sits this far east
        self.base_e = ball_e
        self.weave = weave
        self.lag = 0.0
        self.loss = 0.0
        self.a_fwd = self.a_lat = self.a_yaw = 0.0
        self.ball_speed = ball_speed
        self.gimbal = 0.0
        self.t = 0.0

    def gimbal_to(self, want_deg, dt):
        """Slew toward a commanded pitch at a believable rate. The real gimbal
        is fast but not instant, and pretending it is would hide any lag the
        cascade introduces."""
        rate = 40.0            # deg/s
        err = want_deg - self.gimbal
        self.gimbal += max(-rate * dt, min(rate * dt, err))

    def step(self, dt, yaw_rate, v_fwd, v_lat, v_vert, phase):
        # first-order lag plus dropped commands: what a real airframe on a
        # lossy link does, and what the frictionless version hid
        if self.lag > 0:
            import random as _r
            if self.loss and _r.random() < self.loss:
                v_fwd, v_lat, yaw_rate = self.a_fwd, self.a_lat, self.a_yaw
            k = min(1.0, dt / self.lag)
            self.a_fwd += k * (v_fwd - self.a_fwd)
            self.a_lat += k * (v_lat - self.a_lat)
            self.a_yaw += k * (yaw_rate - self.a_yaw)
            v_fwd, v_lat, yaw_rate = self.a_fwd, self.a_lat, self.a_yaw
        self.head = (self.head + math.degrees(yaw_rate) * dt + 180) % 360 - 180
        h = math.radians(self.head)
        vn = v_fwd * math.cos(h) - v_lat * math.sin(h)
        ve = v_fwd * math.sin(h) + v_lat * math.cos(h)
        self.n += vn * dt
        self.e += ve * dt
        self.alt = max(0.0, self.alt + v_vert * dt)
        # the ball is dribbled north for a while, then south, then north
        if phase > 0:
            leg = int(self.t / 12.0) % 2
            self.ball_n += (self.ball_speed if leg == 0 else -self.ball_speed) * dt
            if self.weave:
                self.ball_e = self.base_e + self.weave * math.sin(self.t * 0.35)
        self.t += dt

    # --- what the camera would report --------------------------------
    def view(self):
        dn = self.ball_n - self.n
        de = self.ball_e - self.e
        ground = math.hypot(dn, de)
        if ground < 0.2 or self.alt < 0.5:
            return None, None, None
        bearing = math.degrees(math.atan2(de, dn))            # world
        ex = math.radians((bearing - self.head + 180) % 360 - 180)
        theta = math.degrees(math.atan2(self.alt, ground))     # true depression
        # ey: how far the ball sits off the camera axis, vertically
        ey = math.radians(theta - abs(self.gimbal))
        # field of view: Mini 3 is about +/-37 deg horizontal, +/-21 vertical
        if abs(math.degrees(ex)) > 37 or abs(math.degrees(ey)) > 21:
            return None, None, None
        return ex, ey, theta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ball-east", type=float, default=10.0)
    ap.add_argument("--ball-speed", type=float, default=2.0)
    ap.add_argument("--weave", type=float, default=0.0,
                    help="metres. The ball also drifts toward and away from "
                         "the rail by this much, which is the ONLY thing that "
                         "exercises the gimbal cascade -- a ball running "
                         "straight up and down the line never changes its "
                         "distance, so the camera never has to tilt.")
    ap.add_argument("--start-heading", type=float, default=150.0,
                    help="degrees; deliberately NOT pointing at the ball, so "
                         "the search has to find it")
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--tele-hz", type=float, default=2.0,
                    help="how often telemetry actually updates. The real "
                         "aircraft gives 2 Hz; the loop runs at 20. Set it "
                         "to 20 to see what the old, flattering simulator "
                         "was showing.")
    ap.add_argument("--lag", type=float, default=0.0,
                    help="seconds. The aircraft reaches only part of the "
                         "commanded velocity, first-order. THE SIMULATOR HAD "
                         "NO LAG, which is exactly why it passed an "
                         "along-track loop that fed its own command back into "
                         "its ball-speed estimate: with instant response the "
                         "two terms cancel perfectly. On the aircraft they do "
                         "not. Any velocity loop must be tested with this.")
    ap.add_argument("--loss", type=float, default=0.0,
                    help="fraction of commands that never arrive, 0..1. "
                         "Flights have been losing 13-48%.")
    ap.add_argument("--seed", type=int, default=0,
                    help="the dropped-command draw is random; fix it so two "
                         "runs are comparable")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    dt = 1.0 / config.CONTROL_HZ
    sim = Sim(ball_e=a.ball_east, ball_speed=a.ball_speed, weave=a.weave)
    sim.lag, sim.loss = a.lag, a.loss
    import random as _rnd
    _rnd.seed(a.seed)
    sim.head = a.start_heading
    alt_target = config.SHOTS["side"]["altitude_m"]
    msn = mission.Mission(alt_target=alt_target, park_deg=config.PARK_PITCH_DEG)

    seen_states = []
    t = 0.0
    worst_cross = 0.0
    paced = []
    headings, gimbals, exs, eys, vlats, vfwds = [], [], [], [], [], []
    bailouts = 0; was_rail = False
    last_tele = -1e9
    held = dict(location=dict(latitude=0.0, longitude=0.0, altitude=sim.alt),
                heading=sim.head, gimbalAttitude=dict(pitch=sim.gimbal))
    lost = 0
    while t < a.seconds:
        ex, ey, theta = sim.view()
        seen = ex is not None
        lat, lon = ne_to_latlon(sim.n, sim.e)
        # TELEMETRY DOES NOT ARRIVE AT THE LOOP RATE. Measured off flight
        # 141051: heading, GPS and altitude all change at 2 Hz while the
        # loop runs at 20. Every derivative built on them was being divided
        # by a tenth of the time it really took. The simulator hid that for
        # six flights by handing over fresh values every tick, so it now
        # holds them exactly as the aircraft does.
        if t - last_tele >= 1.0 / a.tele_hz:
            held = dict(location=dict(latitude=lat, longitude=lon,
                                      altitude=sim.alt),
                        heading=sim.head,
                        gimbalAttitude=dict(pitch=sim.gimbal))
            last_tele = t
        tl = held

        # what the real controller would produce: yaw at the ball, fly
        # forward/back on the vertical error
        c = dict(state="TRACKING" if seen else "HOLD",
                 ex_raw=ex, ey_raw=ey, theta_smooth_deg=theta,
                 yaw_rate=0.0, v_forward=0.0, v_lateral=0.0, v_vertical=0.0)
        if seen:
            c["yaw_rate"] = max(-0.35, min(0.35, config.GAINS["k_yaw"] * ex))
            c["v_forward"] = max(-1.0, min(1.0,
                                 -config.GAINS["k_forward"] * ey))

        # altitude loop runs underneath everything
        err = sim.alt - alt_target
        v_vert = 0.0 if abs(err) <= config.ALT_HOLD["deadband_m"] else \
            max(-0.35, min(0.35, -config.GAINS["k_alt"] * err))
        ov = msn.step(t, c, tl, sim.alt, seen, dt)
        if ov:
            c.update(ov)
        # the camera goes where the mission asks, or back to the park angle
        want = msn.gimbal_want if (msn.state == msn.RAIL
                                   and msn.gimbal_want is not None) \
            else -config.PARK_PITCH_DEG
        sim.gimbal_to(want, dt)

        sim.step(dt, c["yaw_rate"], c["v_forward"], c["v_lateral"], v_vert,
                 phase=1 if msn.state == msn.RAIL else 0)

        if msn.state == "SEARCH" and was_rail: bailouts += 1
        was_rail = (msn.state == "RAIL")
        if msn.state not in seen_states:
            seen_states.append(msn.state)
        if msn.state == msn.RAIL:
            vlats.append(c["v_lateral"]); vfwds.append(c["v_forward"])
            worst_cross = max(worst_cross, abs(msn.cross_m))
            paced.append(abs(sim.ball_n - sim.n))
            headings.append(abs((sim.head - msn.hold_head + 180) % 360 - 180))
            gimbals.append(abs(sim.gimbal))
            if ex is not None:
                exs.append(abs(math.degrees(ex)))
                eys.append(abs(math.degrees(ey)))
            else:
                lost += 1
        if a.verbose and int(t * config.CONTROL_HZ) % 20 == 0:
            print("%5.1f %-8s head %+6.1f alt %4.1f  drone N%+6.1f E%+6.1f  "
                  "ball N%+6.1f  ex %s"
                  % (t, msn.state, sim.head, sim.alt, sim.n, sim.e, sim.ball_n,
                     "  --" if ex is None else "%+5.1f" % math.degrees(ex)))
        t += dt

    print("\nstates reached: %s" % " -> ".join(seen_states))
    ok = msn.RAIL in seen_states
    print("reached RAIL:   %s" % ("YES" if ok else "NO"))
    if ok:
        print("rail locked at N%+.1f E%+.1f, ball to the %s"
              % (sim.n - msn.along_m, sim.e - msn.cross_m,
                 "east" if msn.side > 0 else "west"))
        print("worst drift off the line: %.2f m   (governor %.1f)   "
              "line crept %+.2f m"
              % (worst_cross, config.RAIL["max_cross_m"], msn.trim_m))
        if paced:
            import statistics
            print("how far the ball got ahead/behind: median %.1f m, worst %.1f m"
                  % (statistics.median(paced), max(paced)))
        print("final: drone N%+.1f, ball N%+.1f, gap %.1f m"
              % (sim.n, sim.ball_n, abs(sim.n - sim.ball_n)))
        if headings:
            import statistics as st
            print("heading held to within %.1f deg of perpendicular (worst)"
                  % max(headings))
            print("gimbal used %.1f to %.1f deg  (park %.0f, allowed %.1f)"
                  % (min(gimbals), max(gimbals), config.PARK_PITCH_DEG,
                     config.RAIL["gim_range_deg"]))
        if exs:
            print("ball off centre: horizontal median %.1f deg / worst %.1f, "
                  "vertical median %.1f / worst %.1f"
                  % (st.median(exs), max(exs), st.median(eys), max(eys)))
        print("frames with the ball out of view while on the rail: %d" % lost)
        print("times it gave up the rail and fell back to searching: %d" % bailouts)
        if vlats:
            import math as _m
            sw = sum(1 for x, y in zip(vlats, vlats[1:]) if x * y < 0)
            mag = [_m.hypot(a_, b_) for a_, b_ in zip(vlats, vfwds)]
            print("translation command: median %.2f m/s, worst %.2f, "
                  "%d sign flips in %.0f s  %s"
                  % (st.median(mag), max(mag), sw, len(vlats) / config.CONTROL_HZ,
                     "<-- OSCILLATING" if sw > 8 or max(mag) > 4.0 else "(stable)"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
