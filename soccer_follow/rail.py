"""Rail geometry. Used once you have drone telemetry; unused in the
offline image-space pipeline, but here so Phase 4 is a drop-in.

Frames: local NED in metres, relative to the takeoff point.
  north (+x), east (+y), down (+z).  Altitude = -z.
"""
import math
import numpy as np
import config


class Rail:
    """A straight line in space, set by flying to each end and recording."""

    def __init__(self, a_ned, b_ned):
        self.A = np.asarray(a_ned, float)
        self.B = np.asarray(b_ned, float)
        d = self.B - self.A
        d[2] = 0.0                              # a rail is horizontal
        L = np.linalg.norm(d)
        if L < 1.0:
            raise ValueError("rail endpoints are less than a metre apart")
        self.u = d / L
        self.length = L

    def progress(self, p_ned):
        """How far along the rail a point sits, in metres from A."""
        return float(np.dot(np.asarray(p_ned, float) - self.A, self.u))

    def cross_track(self, p_ned):
        """Horizontal offset vector from the rail to a point."""
        v = np.asarray(p_ned, float) - self.A
        c = v - np.dot(v, self.u) * self.u
        c[2] = 0.0
        return c


def rail_command(rail, drone_ned, drone_yaw, drone_alt, ball_ned, ball_vel_ned,
                 shot, gains=None, limits=None):
    """The whole rail control law. Returns a dict of body-frame commands.

    Identical for the side shot and the front shot - only `shot` differs.
    """
    g = gains or config.GAINS
    lim = limits or config.LIMITS

    b = np.asarray(ball_ned, float) + np.asarray(ball_vel_ned, float) * config.T_DEAD_S

    s_ball  = rail.progress(b)
    s_drone = rail.progress(drone_ned)
    cross   = rail.cross_track(drone_ned)

    # along-track error, with the front-shot safety floor applied FIRST
    want = s_ball + shot["along_offset_m"]
    if shot["along_offset_m"] > 0:                      # leading the ball
        want = max(want, s_ball + lim["min_range_m"])
    want = float(np.clip(want, 0.0, rail.length))       # stay between the ends

    v_along = _clip(g["k_along"] * (want - s_drone), lim["v_forward"])
    v_world = v_along * rail.u - g["k_cross"] * cross
    v_world[2] = -_clip(g["k_alt"] * (shot["altitude_m"] - drone_alt),
                        lim["v_vertical"])

    # nose points at the ball, always - this is what makes the side shot crab
    # sideways and the front shot fly backwards without either being special
    yaw_set = math.atan2(b[1] - drone_ned[1], b[0] - drone_ned[0])
    yaw_rate = _clip(g["k_yaw"] * _wrap(yaw_set - drone_yaw), lim["yaw_rate"])

    return dict(v_world=v_world, yaw_rate=yaw_rate,
                s_error=want - s_drone, cross_track=float(np.linalg.norm(cross)))


def world_to_body(v_world, yaw):
    """NED world velocity -> body (forward, right, down), for Virtual Stick."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([ c * v_world[0] + s * v_world[1],
                     -s * v_world[0] + c * v_world[1],
                      v_world[2]])


def _clip(v, lim):
    return float(max(-lim, min(lim, v)))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi
