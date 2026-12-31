"""
Step 5 (architecture Layer 6) — Appearance / team color.

Each track gets a robust torso color (Lab a,b chroma + down-weighted L), sampled from several of
its detections on the ORIGINAL frames. Used by the re-linker to resolve NON-isolated links: merge
a fragment to its same-color continuation even when another (different-color) player is at the link
-- e.g. a base runner arriving where a fielder stands. Pairwise color distance only (no global team
assignment needed here).

  colors = compute_colors(tracks, VIDEO)     # {track_id: np.array([a, b, 0.3*L])}
"""
import os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracking.phase2_team import torso_feat

def compute_colors(tracks, video, start=4000, orig_step=2, n_samples=14):
    need = {}                                    # orig_frame -> [(tid, box)]
    for t in tracks:
        ds = t.dets
        idx = np.linspace(0, len(ds)-1, min(n_samples, len(ds))).astype(int)
        for i in idx:
            need.setdefault(ds[i]["frame"], []).append((t.id, ds[i]["box"]))
    if not need:
        return {}
    maxneed = max(need)
    acc = {}
    cap = cv2.VideoCapture(video); cap.set(1, start); fnum = start
    while fnum <= maxneed:
        ok, im = cap.read()
        if not ok:
            break
        if fnum in need:
            for tid, box in need[fnum]:
                fe = torso_feat(im, box)
                if fe is not None:
                    acc.setdefault(tid, []).append(fe)
        if orig_step == 2:
            cap.read()                           # skip duplicate (mirror detect_pass frame access)
        fnum += orig_step
    cap.release()
    return {tid: np.median(np.array(f), axis=0) for tid, f in acc.items() if f}

def color_dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b))) if (a is not None and b is not None) else 1e9
