"""
Phase 2 — Team split by shirt color.

The torso is the one thing even an oblique/overhead camera sees well, so a 2-way color
cluster is the reliable team backbone. We sample the CENTRAL-UPPER torso (avoiding head,
legs, grass, and neighbors), use Lab *chroma* (a,b) with lightness down-weighted so shadows
don't move teams, aggregate a robust median color per track, then k-means(k=2) across tracks.

Upgrade seam: swap torso_feat() for a SigLIP crop embedding (roboflow/sports) when
transformers is available — the cluster-and-assign logic is unchanged.

  assign_teams(tracks, get_frame) -> sets track.team in {0,1}
"""
import numpy as np, cv2


def torso_feat(img, box):
    """robust team-color feature from the central-upper torso: [a, b, 0.3*L] in Lab."""
    if img is None:
        return None
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box; w = x2 - x1; h = y2 - y1
    cx1 = int(max(x1 + 0.28 * w, 0)); cx2 = int(min(x2 - 0.28 * w, W))
    cy1 = int(max(y1 + 0.18 * h, 0)); cy2 = int(min(y1 + 0.55 * h, H))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return None
    lab = cv2.cvtColor(img[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    med = np.median(lab, axis=0)                 # median = robust to grass/skin pixels at edges
    return np.array([med[1], med[2], 0.3 * med[0]], np.float32)   # chroma dominant, lightness light


def track_color(track, get_frame, n=14):
    dets = track.dets
    idx = np.linspace(0, len(dets) - 1, min(n, len(dets))).astype(int)
    feats = []
    for i in idx:
        f = torso_feat(get_frame(dets[i].frame), dets[i].box)
        if f is not None:
            feats.append(f)
    return np.median(feats, axis=0) if feats else None


def assign_teams(tracks, get_frame):
    """cluster tracks into 2 teams by torso color; sets track.team. Returns (team_colors, n_assigned)."""
    cols, valid = [], []
    for t in tracks:
        c = track_color(t, get_frame)
        if c is not None:
            cols.append(c); valid.append(t)
    if len(cols) < 2:
        for t in valid:
            t.team = 0
        return None, len(valid)
    X = np.array(cols, np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, lbl, cen = cv2.kmeans(X, 2, None, crit, 6, cv2.KMEANS_PP_CENTERS)
    for t, l in zip(valid, lbl.flatten()):
        t.team = int(l)
    return cen, len(valid)
