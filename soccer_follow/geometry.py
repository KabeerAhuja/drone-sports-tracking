"""Range and depression angle from telemetry, not from the ball's diameter.

The idea this file exists for: the drone already knows two things very well --
how high it is (telemetry) and where the camera is pointed (gimbal attitude).
Together with where the ball sits in the frame, that is a complete triangle:

        drone  o
               |\\
               | \\        theta = depression angle to the BALL
             h |  \\  R    R     = slant range
               |th \\      g     = ground distance
               |____o\\
                  g   ball

        theta = gimbal_pitch  -  vertical_bearing_of_ball
        R     = h / sin(theta)
        g     = h / tan(theta)

Why this beats measuring the ball's diameter:

  * altitude and gimbal pitch are smooth, filtered, high-rate telemetry
    channels. Ball diameter is 2*sqrt(area/pi) of a ~17 px blob and it moves
    several pixels frame to frame. In mock testing one bad diameter reported
    22 m instead of 10 and commanded 4 m/s straight at the subject.
  * it needs no D_SCALE. Nothing to calibrate with a tape measure.
  * it works with the gimbal FIXED, which is the mode that flies first. The
    gimbal pitch is then just a constant.

And the two estimates are independent, so each one checks the other:
R_geom / R_diameter is exactly the D_SCALE correction, measured in the air.
"""
import math
import config


def ball_depression_deg(gimbal_pitch_deg, ey_rad):
    """Depression angle from horizontal down to the BALL, in degrees.

    gimbal_pitch_deg is DJI's convention: negative looks down.
    ey_rad is the ball's vertical bearing in the image, positive DOWN.

    Subtracting ey is what makes this valid while the gimbal is still
    slewing -- the outer loop does not have to wait for the inner one to
    settle before its measurement means anything.
    """
    return -float(gimbal_pitch_deg) + math.degrees(ey_rad)


def range_from_geometry(alt_m, theta_deg):
    """Slant range to the ball. NaN if the triangle is not usable."""
    if alt_m is None or alt_m < config.GEOM["min_alt_m"]:
        return float("nan")
    if theta_deg < config.GEOM["min_theta_deg"] or theta_deg > 89.5:
        # Near the horizon a small angle error becomes an enormous range
        # error: at 5 deg, one degree of gimbal bias moves the answer by 20%.
        return float("nan")
    return float(alt_m) / math.sin(math.radians(theta_deg))


def ground_distance(alt_m, theta_deg):
    if alt_m is None or theta_deg <= 0.0 or theta_deg >= 89.5:
        return float("nan")
    return float(alt_m) / math.tan(math.radians(theta_deg))


def geometry_for_angle(alt_m, theta_deg):
    """What the shot looks like: (slant range, ground distance)."""
    return range_from_geometry(alt_m, theta_deg), ground_distance(alt_m, theta_deg)


class ScaleEstimator:
    """Watches R_geom against R_diameter and reports the D_SCALE they imply.

    Never touches config on its own. It prints a number; you decide whether
    to write it down. An estimator that silently retunes the thing measuring
    it is how you end up unable to explain any of your own numbers.
    """

    def __init__(self, alpha=0.02):
        self.alpha = alpha
        self.ratio = None
        self.n = 0

    def update(self, r_geom, r_diam_uncorrected):
        """r_diam_uncorrected: the pinhole range BEFORE D_SCALE is applied."""
        if (r_geom is None or r_diam_uncorrected is None
                or math.isnan(r_geom) or math.isnan(r_diam_uncorrected)
                or r_geom <= 0 or r_diam_uncorrected <= 0):
            return
        # d_true/d_bright = R_uncorrected / R_geom
        r = r_diam_uncorrected / r_geom
        if not (0.5 < r < 3.0):        # obvious nonsense, drop it
            return
        self.ratio = r if self.ratio is None else \
            self.ratio + self.alpha * (r - self.ratio)
        self.n += 1

    def report(self):
        if self.ratio is None or self.n < 100:
            return None
        return dict(d_scale=round(self.ratio, 3), samples=self.n,
                    current=config.D_SCALE)
