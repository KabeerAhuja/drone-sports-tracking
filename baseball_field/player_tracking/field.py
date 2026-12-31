"""
Layer 1 — Field coordinate system (homography).

The one foundation under the whole tracker: image pixels <-> field FEET.
Convention: home=(0,0), +x toward 1B, +y toward 2B/CF (NFHS 90ft diamond).
Corners are the user-corrected, visually-validated pixels for the SEG1 static framing.

  F = Field()
  x,y = F.img2field(u,v)      # pixels -> feet
  u,v = F.field2img(x,y)      # feet   -> pixels
  F.in_fair(x,y)             # fair-territory test (triangle from home + tol)
  F.draw(img)                # overlay grid + diamond + foul lines + mound circle
"""
import numpy as np, cv2

BASE = 90.0
S = BASE / np.sqrt(2)                  # 63.64 ft (base at 45 deg)
# user-corrected corners (SEG1 ~ t 76-541s, static camera)
CORNERS = {"HOME": (850, 300), "1B": (460, 500), "2B": (1050, 730), "3B": (1365, 405)}
WORLD   = {"HOME": (0.0, 0.0), "1B": (S, S), "2B": (0.0, 2 * S), "3B": (-S, S)}
MOUND_CENTER = (0.0, 59.0)             # independent check point (NOT used in the fit)
RUBBER_FRONT = (0.0, 60.5)


class Field:
    def __init__(self, corners=None):
        self.corners = corners or CORNERS
        ip = np.array([self.corners[k] for k in ("HOME", "1B", "2B", "3B")], np.float32)
        wp = np.array([WORLD[k]        for k in ("HOME", "1B", "2B", "3B")], np.float32)
        self.Hi2w, _ = cv2.findHomography(ip, wp)
        self.Hw2i = np.linalg.inv(self.Hi2w)

    def img2field(self, u, v):
        q = self.Hi2w @ [u, v, 1.0]; return float(q[0] / q[2]), float(q[1] / q[2])

    def field2img(self, x, y):
        q = self.Hw2i @ [x, y, 1.0]; return int(round(q[0] / q[2])), int(round(q[1] / q[2]))

    def in_fair(self, x, y, tol=6.0):
        """fair triangle from home (between the foul lines + tol) PLUS a home-plate zone
        behind the plate so the catcher / umpire / batter are kept (not intentionally dropped)."""
        t = tol * np.sqrt(2)
        fair = (y >= x - t) and (y >= -x - t) and (0.0 <= y <= 260.0)
        home_zone = (-20.0 <= y <= 8.0) and (abs(x) <= 16.0)
        return fair or home_zone

    def dist_ft(self, uv1, uv2):
        a = np.array(self.img2field(*uv1)); b = np.array(self.img2field(*uv2))
        return float(np.linalg.norm(a - b))

    def draw(self, im, grid=True, labels=True, foul=True):
        W2 = self.field2img
        if grid:
            for gx in range(-90, 91, 15):
                p = [W2(gx, gy) for gy in range(-10, 151, 10)]
                for a, b in zip(p, p[1:]): cv2.line(im, a, b, (150, 190, 70), 1, cv2.LINE_AA)
            for gy in range(0, 151, 15):
                p = [W2(gx, gy) for gx in range(-95, 96, 10)]
                for a, b in zip(p, p[1:]): cv2.line(im, a, b, (150, 190, 70), 1, cv2.LINE_AA)
        if foul:
            cv2.line(im, W2(0, 0), W2(230, 230), (0, 220, 255), 2, cv2.LINE_AA)
            cv2.line(im, W2(0, 0), W2(-230, 230), (0, 220, 255), 2, cv2.LINE_AA)
        # 90ft diamond
        dia = [W2(0, 0), W2(S, S), W2(0, 2 * S), W2(-S, S)]
        cv2.polylines(im, [np.array(dia)], True, (255, 255, 255), 3, cv2.LINE_AA)
        # mound circle (INDEPENDENT check: center (0,59), r=9ft)
        th = np.linspace(0, 2 * np.pi, 48)
        mo = [W2(9 * np.cos(t), 59 + 9 * np.sin(t)) for t in th]
        for a, b in zip(mo, mo[1:]): cv2.line(im, a, b, (255, 0, 255), 2, cv2.LINE_AA)
        if labels:
            for k, c in (("HOME", (0, 0, 255)), ("1B", (0, 255, 0)), ("2B", (255, 150, 0)), ("3B", (0, 255, 255))):
                p = W2(*WORLD[k]); cv2.drawMarker(im, p, c, cv2.MARKER_TILTED_CROSS, 26, 3)
                cv2.putText(im, k, (p[0] + 9, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
        return im
