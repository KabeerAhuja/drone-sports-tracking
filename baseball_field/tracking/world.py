"""
Field world-model (feet). Convention matches the rest of the project:
  HOME = (0,0) · +y toward CENTER FIELD (2nd base) · +x toward 3rd base · -x toward 1st base.

Baseball dimensions are configurable by level (regulation 90' bases / 60.5' mound default;
Little League is 60 / 46; many softball fields 60 / 43). Phase 0 calibration maps clicked
image landmarks to these coordinates, so getting the level right makes the map metric-true.
"""
import numpy as np


class FieldSpec:
    def __init__(self, base=90.0, mound=60.5, name="regulation"):
        self.base = float(base); self.mound = float(mound); self.name = name
        d = self.base / np.sqrt(2.0)                       # lateral/forward offset of 1B,3B
        self.landmarks = {                                  # surveyable points for calibration
            "home":   (0.0,      0.0),
            "1B":     (-d,       d),
            "2B":     (0.0,      2 * d),
            "3B":     (d,        d),
            "rubber": (0.0,      self.mound),
        }
        # nominal defensive alignment (feet) — used only to label detected fielders by ROLE
        s = self.base / 90.0                                # scale outfield etc. with base size
        self.roles = {
            "P":  (0.0,        self.mound),
            "C":  (0.0,        -5.0),
            "1B": (-48.0 * s,  82.0 * s),
            "2B": (-30.0 * s,  120.0 * s),
            "SS": (30.0 * s,   120.0 * s),
            "3B": (48.0 * s,   82.0 * s),
            "LF": (95.0 * s,   180.0 * s),
            "CF": (0.0,        220.0 * s),
            "RF": (-95.0 * s,  180.0 * s),
        }
        # offense zones (centroids) for non-fielder roles
        self.offense = {
            "batter":  (6.0,  0.0),          # either box; refined by side at runtime
            "runner1": self.landmarks["1B"],
            "runner2": self.landmarks["2B"],
            "runner3": self.landmarks["3B"],
        }

    def landmark_pts(self, names):
        return np.array([self.landmarks[n] for n in names], float)

    def role_names(self):
        return list(self.roles.keys())

    def role_pts(self):
        return np.array([self.roles[r] for r in self.role_names()], float)

    def in_fair(self, x, y, tol=8.0):
        """inside fair territory wedge (between the foul lines) out to the outfield + tol."""
        return (-tol <= y <= 420.0) and (abs(x) <= y + tol * 1.42)


REGULATION = FieldSpec(90.0, 60.5, "regulation")
LITTLE_LEAGUE = FieldSpec(60.0, 46.0, "little_league")
# our softball test field (home->rubber tape-measured 45 ft); base unknown -> approximate for tests
SOFTBALL_TEST = FieldSpec(60.0, 45.0, "softball_test")
