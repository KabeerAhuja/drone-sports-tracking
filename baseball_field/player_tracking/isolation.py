"""
Layer 8 — Isolation / rolling-window context  (+ Step-5 color gate).

Re-link a fragment to its continuation when the link is UNAMBIGUOUS:
  - GAP: a ends, b starts later, reachable, and ISOLATED (no other player within iso_radius) OR
    COLOR-RESOLVED (a~b in color, the interfering player a different color).
  - OVERLAP / split: b spawned where a already is (spawn co-location) and the two tracks ALTERNATE
    (rarely co-occur) -> one flickering/double-tracked player.

Order-INDEPENDENT: every candidate link is scored on the ORIGINAL (unmutated) tracks; each track
keeps its single best successor; successors are unioned into groups; each group is combined once
(earlier dets up to where the next starts, then the next's live dets) -> no teleports, no
greedy-mutation fragility.

  merged, log = isolation_relink(tracks, colors=COLORS)
"""
import numpy as np
from appearance import color_dist


def isolation_relink(tracks, fps=25, orig_step=2, max_speed=25.0, iso_radius=18.0,
                     coloc_radius=6.0, max_gap_s=8.0, max_link_dist=40.0, margin=6.0,
                     colors=None, color_thr=22.0, co_occur_thr=0.35, color_hard_thr=40.0,
                     speed_cap=40.0):
    fps_orig = fps * orig_step
    max_gap = max_gap_s * fps_orig
    fpos = {t.id: {d["frame"]: np.asarray(d["field"], float) for d in t.dets} for t in tracks}
    byid = {t.id: t for t in tracks}
    pos_at = {}
    for t in tracks:
        for f, p in fpos[t.id].items():
            pos_at.setdefault(f, []).append((t.id, p))

    def interp(t, frame):
        ds = t.dets
        if frame < ds[0]["frame"] or frame > ds[-1]["frame"]:
            return None
        lo, hi = ds[0], ds[-1]
        for i in range(1, len(ds)):
            if ds[i]["frame"] >= frame:
                lo, hi = ds[i-1], ds[i]; break
        f0, f1 = lo["frame"], hi["frame"]
        p0, p1 = np.asarray(lo["field"], float), np.asarray(hi["field"], float)
        return p0 if f1 == f0 else p0 + (p1-p0)*((frame-f0)/(f1-f0))

    def nearest_other(frame, pt, exclude):
        m, mt = 1e9, None
        for tid, p in pos_at.get(frame, ()):
            if tid in exclude:
                continue
            d = float(np.hypot(p[0]-pt[0], p[1]-pt[1]))
            if d < m:
                m, mt = d, tid
        return m, mt

    def junction_ok(a, b):
        """physical speed of the single junction the merge creates (a's last det before b -> b start)."""
        bs = b.dets[0]["frame"]
        ap = [d for d in a.dets if d["frame"] < bs]
        if not ap:
            return True
        p, q = ap[-1], b.dets[0]
        df = q["frame"] - p["frame"]
        if df <= 0:
            return True
        dd = float(np.hypot(p["field"][0]-q["field"][0], p["field"][1]-q["field"][1]))
        return dd / (df / fps_orig) <= speed_cap

    def eval_link(a, b):
        """(valid, score, how) for linking a -> b, scored on ORIGINAL trajectories."""
        a_s, a_e = a.dets[0]["frame"], a.dets[-1]["frame"]
        b_s, b_e = b.dets[0]["frame"], b.dets[-1]["frame"]
        if b_s < a_s or b_s > a_e + max_gap:
            return (False, 0, None)
        excl = {a.id, b.id}
        if max(a_s, b_s) <= min(a_e, b_e):                 # OVERLAP / split
            ovf = range(max(a_s, b_s), min(a_e, b_e) + 1, orig_step)
            af, bf = fpos[a.id], fpos[b.id]
            either = sum(1 for f in ovf if f in af or f in bf)
            if either == 0:
                return (False, 0, None)
            co = sum(1 for f in ovf if f in af and f in bf) / either
            if co > co_occur_thr:
                return (False, 0, None)
            pab = interp(a, b_s)
            if pab is None:
                return (False, 0, None)
            ps = np.asarray(b.dets[0]["field"], float)
            spawn_d = float(np.hypot(pab[0]-ps[0], pab[1]-ps[1]))
            if spawn_d > coloc_radius:
                return (False, 0, None)
            if colors is not None and color_dist(colors.get(a.id), colors.get(b.id)) > color_hard_thr:
                return (False, 0, None)
            if not junction_ok(a, b):
                return (False, 0, None)
            return (True, spawn_d, "overlap")
        else:                                               # GAP
            gap = b_s - a_e
            pe = np.asarray(a.dets[-1]["field"], float); ps = np.asarray(b.dets[0]["field"], float)
            dist = float(np.hypot(pe[0]-ps[0], pe[1]-ps[1]))
            gap_s = gap / fps_orig
            if dist > min(max_speed*gap_s + margin, max_link_dist):
                return (False, 0, None)
            mf = (a_e+b_s)//2; mid = (pe+ps)/2
            iso_d, iso_t = min([nearest_other(a_e, pe, excl), nearest_other(b_s, ps, excl),
                                nearest_other(mf, mid, excl)], key=lambda x: x[0])
            if iso_d < iso_radius:
                if colors is None:
                    return (False, 0, None)
                ca, cb, cc = colors.get(a.id), colors.get(b.id), colors.get(iso_t)
                if not (ca is not None and cb is not None and cc is not None
                        and color_dist(ca, cb) < color_thr and color_dist(ca, cc) > color_thr):
                    return (False, 0, None)
                how = "color"
            else:
                how = "iso"
            if not junction_ok(a, b):
                return (False, 0, None)
            return (True, dist + gap_s, how)

    # 1) each track's single best successor (scored on original tracks)
    succ, how_of = {}, {}
    order = sorted(tracks, key=lambda t: t.dets[0]["frame"])
    for a in order:
        best, bscore, bhow = None, 1e9, None
        for b in order:
            if b is a:
                continue
            ok, sc, how = eval_link(a, b)
            if ok and sc < bscore:
                best, bscore, bhow = b.id, sc, how
        if best is not None:
            succ[a.id] = best; how_of[(a.id, best)] = bhow

    # 2) union successor edges into groups
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for aid, bid in succ.items():
        par[find(aid)] = find(bid)
    groups = {}
    for t in tracks:
        groups.setdefault(find(t.id), []).append(t)

    # 3) combine each group once, in time order (truncate-resolution join)
    out, log = [], []
    for root, members in groups.items():
        members.sort(key=lambda t: t.dets[0]["frame"])
        base = members[0]
        for nxt in members[1:]:
            bs = nxt.dets[0]["frame"]
            ap = [d for d in base.dets if d["frame"] < bs]
            ok = True                                    # re-check the ACTUAL junction after truncation
            if ap:
                p, q = ap[-1], nxt.dets[0]
                df = q["frame"] - p["frame"]
                if df > 0:
                    dd = float(np.hypot(p["field"][0]-q["field"][0], p["field"][1]-q["field"][1]))
                    ok = dd / (df / fps_orig) <= speed_cap
            if not ok:
                out.append(nxt)                          # can't join safely -> keep separate (no teleport)
                continue
            base.dets = ap + nxt.dets
            base.dets.sort(key=lambda d: d["frame"])
            log.append((base.id, nxt.id, how_of.get((nxt.id, succ.get(nxt.id, -1)), "grp")))
        out.append(base)
    return out, log
