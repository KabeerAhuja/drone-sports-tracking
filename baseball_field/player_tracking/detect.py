"""
Layer 2 — Detection -> field positions.

raw YOLO person boxes -> drop DJI UI chrome -> keep only fair-territory -> reject boxes the
wrong size for their field position -> project foot-point (bottom-center) to field FEET.

  dets = gate(raws, field, size_model)   # raws: [((x1,y1,x2,y2),conf), ...]
       -> [ {box, conf, foot_px:(u,v), field:(x,y), h_px} ]
  a,b  = fit_size_model(field_y_list, h_px_list)   # expected box height ~ a*y + b
"""
import numpy as np

W, H = 1920, 1080

def ui_ok(u, v):
    """True if the foot-point is NOT on a DJI UI element (fixed screen positions)."""
    if v < 90 or v > 1010:        return False   # top / bottom HUD bars
    if u < 110 or u > 1880:       return False   # left icons / far-right edge
    if u > 1600 and 300 < v < 760: return False  # right-side camera control circles
    if u < 340 and v > 720:       return False   # bottom-left map inset (some segments)
    return True

def fit_size_model(ys, hs):
    """robust line: expected box height (px) as a function of field y (ft).
    Camera is behind CF, so players near the camera (high y / outfield) are TALLER."""
    ys, hs = np.asarray(ys, float), np.asarray(hs, float)
    if len(ys) < 20:
        return (0.0, float(np.median(hs)) if len(hs) else 35.0)
    a, b = np.polyfit(ys, hs, 1)
    for _ in range(3):                         # trim outliers, refit
        pred = a * ys + b; res = hs - pred; s = np.std(res) + 1e-6
        keep = np.abs(res) < 2.5 * s
        if keep.sum() < 10: break
        a, b = np.polyfit(ys[keep], hs[keep], 1)
    return float(a), float(b)

def gate(raws, field, size_model=None, lo=0.45, hi=2.3):
    """apply UI mask + fair gate + (optional) size-vs-position prior; return field dets."""
    out = []
    for (x1, y1, x2, y2), cf in raws:
        u = (x1 + x2) / 2.0; v = y2; h_px = y2 - y1
        if not ui_ok(u, v):
            continue
        x, y = field.img2field(u, v)
        if not field.in_fair(x, y):
            continue
        if h_px < 12 or h_px > 140:            # gross size sanity
            continue
        if size_model is not None:
            a, b = size_model; exp = a * y + b
            if exp > 6 and not (lo * exp <= h_px <= hi * exp):
                continue
        out.append({"box": (x1, y1, x2, y2), "conf": cf, "foot_px": (u, v),
                    "field": (x, y), "h_px": h_px})
    return out
