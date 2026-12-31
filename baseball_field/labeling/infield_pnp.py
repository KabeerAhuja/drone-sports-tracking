"""
THE homography per the plan: PnP from
  - HOME plate         (point, world (0,0))        <- foul-line intersection (pose model)
  - the two FOUL LINES (line constraints, x=+-y)   <- foul pose model (accurate)
  - the RUBBER         (point, world (0,D))         <- rubber model (accurate); also the
                                                       CENTER of the infield circle
  - the INFIELD LINE   (conic: circle radius R_INF about the rubber) <- separate infield model
The infield circle is the WIDE constraint that gives the lateral scale the mound-only
solve lacked. Robust ICP over the visible outfield semicircle.

  python labeling/infield_pnp.py [out.mp4] [step]
"""
import os, sys, glob, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, threading, torch
from ultralytics import YOLO
from pnpl_homography import solve_H, line_homog, WLD_LINES
from framing import framing_status, mask_full

_MPS = torch.backends.mps.is_available()
IMGSZ = 960        # all three models run at 960 (rubber breaks at 640)

D = 45.0           # home -> rubber, TAPE-MEASURED 2026-10-16 (was 45.93 assumed)
R_INF = 48.5       # infield radius from rubber, TAPE-MEASURED (was 50.0 assumed; arc is ~circular, 47-50 ft)
VIDEO = "drone_video/raw/oct13_rc_cache.mp4"
FOUL = (glob.glob("runs/**/foul_pose3/**/last.pt", recursive=True) or glob.glob("runs/**/foul_pose2/**/best.pt", recursive=True) or glob.glob("runs/**/foul_pose/**/best.pt", recursive=True))[0]
RUB = glob.glob("runs/**/field_rubber/**/best.pt", recursive=True)[0]
INF = glob.glob("runs/**/infield/**/best.pt", recursive=True)[0]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def dirt_hsv(img):
    """full dirt region (color) -- more complete coverage than the seg model's mask."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    d = cv2.inRange(hsv, (3, 40, 70), (26, 220, 255))
    d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(d)
    return (lbl == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) if n > 1 else None


def arc_radial_scan(home, f1, f3, dirt, n=44):
    """Sweep rays across the fair wedge (foul1 -> foul3); on each ray return the OUTER
    dirt/grass boundary point. Guarantees full foul-to-foul coverage, bounded by the fouls."""
    Hh, Wd = dirt.shape
    a1 = np.arctan2(f1[1] - home[1], f1[0] - home[0]); a3 = np.arctan2(f3[1] - home[1], f3[0] - home[0])
    diff = np.arctan2(np.sin(a3 - a1), np.cos(a3 - a1))             # short way through the wedge
    pts = []
    for a in a1 + np.linspace(0.0, 1.0, n) * diff:
        d = np.array([np.cos(a), np.sin(a)]); last = None; grass = 0
        for r in range(28, int(1.7 * Wd), 3):
            x, y = int(home[0] + r * d[0]), int(home[1] + r * d[1])
            if not (0 <= x < Wd and 0 <= y < Hh):
                break
            if dirt[y, x]:
                last = (home[0] + r * d[0], home[1] + r * d[1]); grass = 0
            else:
                grass += 1
                if grass >= 10 and last is not None:
                    break
        if last is not None:
            pts.append(last)
    return np.array(pts, float) if len(pts) >= 10 else None


def bind_arc(cnt, home, f1, f3):
    """outfield dirt/grass arc clipped to the fair wedge, one point per lateral slice (1B->3B)."""
    d1, d3 = f1 - home, f3 - home
    toward = d1 / (np.linalg.norm(d1) + 1e-9) + d3 / (np.linalg.norm(d3) + 1e-9)
    toward /= (np.linalg.norm(toward) + 1e-9); lat = np.array([-toward[1], toward[0]])
    s1, s3 = np.sign(cross(d1, d3)), np.sign(cross(d3, d1))
    v = cnt - home
    fair = (np.sign(d1[0] * v[:, 1] - d1[1] * v[:, 0]) == s1) & (np.sign(d3[0] * v[:, 1] - d3[1] * v[:, 0]) == s3)
    outf = (v @ toward) > 0.25 * (v @ toward).max()
    k = cnt[fair & outf]
    if len(k) < 8:
        return None
    vk = k - home; latc = vk @ lat; towc = vk @ toward
    nb = 40; lo, hi = latc.min(), latc.max()
    b = ((latc - lo) / (hi - lo + 1e-9) * nb).astype(int).clip(0, nb - 1)
    arc = [k[np.where(b == i)[0][np.argmax(towc[np.where(b == i)[0]])]] for i in range(nb) if np.any(b == i)]
    return np.array(arc, float)


def detect(foul, rub, inf, img, W, H):
    rp = foul(img, verbose=False, imgsz=IMGSZ)[0]
    if rp.keypoints is None or not len(rp.keypoints.xy) or not len(rp.boxes):
        return None
    home, f1, f3 = rp.keypoints.xy[int(np.argmax(rp.boxes.conf.cpu().numpy()))].cpu().numpy().astype(float)
    rr = rub(img, verbose=False, imgsz=IMGSZ)[0]
    if rr.keypoints is None or not len(rr.keypoints.xy):
        return None
    rk = rr.keypoints.xy[int(np.argmax(rr.boxes.conf.cpu().numpy()))].cpu().numpy().astype(float)
    if len(rk) < 1:
        return None
    rc = rk.mean(0)                                       # rubber MIDPOINT -> world (0, D)
    dirt = dirt_hsv(img)                                  # full dirt region (color)
    if dirt is None:
        return None
    arc = arc_radial_scan(home, f1, f3, dirt)             # ray-sweep boundary, foul-to-foul
    if arc is None:
        return None
    return home, f1, f3, rc, rc, arc                      # tuple keeps 6 slots; [3]==[4]==midpoint


def _parse_detect(rp, rr, img):
    """shared post-processing: build the (home,f1,f3,rc,rc,arc) tuple from foul/rubber results.
    [3] and [4] are both the rubber MIDPOINT (world (0, D))."""
    if rp.keypoints is None or not len(rp.keypoints.xy) or not len(rp.boxes):
        return None
    home, f1, f3 = rp.keypoints.xy[int(np.argmax(rp.boxes.conf.cpu().numpy()))].cpu().numpy().astype(float)
    if rr.keypoints is None or not len(rr.keypoints.xy):
        return None
    rk = rr.keypoints.xy[int(np.argmax(rr.boxes.conf.cpu().numpy()))].cpu().numpy().astype(float)
    if len(rk) < 1:
        return None
    rc = rk.mean(0)
    dirt = dirt_hsv(img)
    if dirt is None:
        return None
    arc = arc_radial_scan(home, f1, f3, dirt)
    if arc is None:
        return None
    return home, f1, f3, rc, rc, arc


def detect_parallel(foul, rub, inf, img, W, H, run_inf=True):
    """Same tuple as detect(), but the three model inferences (foul, rubber, infield) run
    CONCURRENTLY in threads at IMGSZ=960. Returns ((home,f1,f3,rL,rR,arc) or None, framing_ok).
    The infield model is run in parallel so the full per-frame model cost overlaps and its
    mask feeds the framing gate (so the caller needs no separate inf pass)."""
    out = {}

    def _run(k, m):
        out[k] = m(img, verbose=False, imgsz=IMGSZ)[0]

    jobs = [("f", foul), ("r", rub)] + ([("i", inf)] if run_inf else [])
    ths = [threading.Thread(target=_run, args=(k, m)) for k, m in jobs]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if _MPS:
        torch.mps.synchronize()
    det = _parse_detect(out["f"], out["r"], img)
    fok = None
    if run_inf:
        fok, _ = framing_status(mask_full(out["i"], W, H), W, H)
    return det, fok


def foul_arc_intersection(home, d, arc):
    """image point where the foul ray (home + s*d, s>0) meets the infield arc. Prefer the
    analytic crossing of the ray with the ELLIPSE fit to the arc (sub-pixel, outfield root);
    fall back to the nearest arc point if the fit/intersection is degenerate."""
    du = d / (np.linalg.norm(d) + 1e-9)
    if len(arc) >= 6:
        try:
            (cx, cy), (MA, ma), ang = cv2.fitEllipse(arc.astype(np.float32))
            a, b = MA / 2.0, ma / 2.0; th = np.radians(ang)
            Rt = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])   # world -> ellipse frame
            Hs = Rt @ (home - np.array([cx, cy])); Ds = Rt @ du
            Hs = np.array([Hs[0] / a, Hs[1] / b]); Ds = np.array([Ds[0] / a, Ds[1] / b])  # -> unit circle
            A = Ds @ Ds; B = 2 * (Hs @ Ds); C = Hs @ Hs - 1.0; disc = B * B - 4 * A * C
            if disc >= 0 and A > 1e-9:
                roots = [s for s in ((-B + np.sqrt(disc)) / (2 * A), (-B - np.sqrt(disc)) / (2 * A)) if s > 0]
                if roots:
                    return home + max(roots) * du      # outfield (far) crossing
        except Exception:
            pass
    lat = np.array([-du[1], du[0]])
    return arc[int(np.argmin(np.abs((arc - home) @ lat)))]


W_FOUL = 0.15      # foul lines are the noisy input -> light orientation hint only
W_CORNER = 0.30    # corners are derived from the noisy foul rays -> down-weight
POLY_DEG = 5       # smooth the (correct) arc points with a degree-5 parametric polyfit


def smooth_arc(arc, deg=POLY_DEG, n=44):
    """de-noise the correct arc points: parametric polyfit x(t), y(t), resample evenly."""
    if len(arc) < deg + 2:
        return arc
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]; t = d / (d[-1] + 1e-9)
    px, py = np.polyfit(t, arc[:, 0], deg), np.polyfit(t, arc[:, 1], deg)
    tt = np.linspace(0, 1, n)
    return np.c_[np.polyval(px, tt), np.polyval(py, tt)]


def icp_infield(home, f1, f3, rL, rR, arc, iters=6):
    arc = smooth_arc(arc)                               # <-- polyfit-smoothed, correct points
    rc = (np.asarray(rL, float) + np.asarray(rR, float)) / 2.0   # rubber MIDPOINT -> (0, D)
    l1, l3 = line_homog(home, f1 - home), line_homog(home, f3 - home)
    t = (D + np.sqrt(max(2 * R_INF ** 2 - D ** 2, 0.0))) / 2.0
    i1 = foul_arc_intersection(home, f1 - home, arc); i3 = foul_arc_intersection(home, f3 - home, arc)
    base_ip = np.array([home, rc, i1, i3])
    base_wp = np.array([[0, 0], [0, D], [t, t], [-t, t]], float)
    base_w = [3.0, 3.0, W_CORNER, W_CORNER]             # home + rubber-midpoint high, corners low
    lw = [W_FOUL, W_FOUL]
    seed = np.c_[R_INF * np.cos(np.linspace(0, np.pi, len(arc))), D + R_INF * np.sin(np.linspace(0, np.pi, len(arc)))]
    H = solve_H(np.vstack([base_ip, arc]), np.vstack([base_wp, seed]), [l1, l3], WLD_LINES,
                pt_w=base_w + [1.0] * len(arc), line_w=lw)
    phis = np.linspace(0, np.pi, 90); wc = np.c_[R_INF * np.cos(phis), D + R_INF * np.sin(phis)]
    for _ in range(iters):
        proj = (H @ np.c_[wc, np.ones(len(wc))].T).T; proj = proj[:, :2] / proj[:, 2:3]
        ip, wp = list(base_ip), list(base_wp)
        for wci, pp in zip(wc, proj):
            j = int(np.argmin(np.linalg.norm(arc - pp, axis=1)))
            if np.linalg.norm(arc[j] - pp) < 60:
                ip.append(arc[j]); wp.append(wci)
        H = solve_H(np.array(ip), np.array(wp), [l1, l3], WLD_LINES,
                    pt_w=base_w + [1.0] * (len(ip) - len(base_ip)), line_w=lw)
    Hi = np.linalg.pinv(H)
    w = (Hi @ np.c_[arc, np.ones(len(arc))].T).T; w = w[:, :2] / w[:, 2:3]
    resid = float(np.mean(np.abs(np.linalg.norm(w - [0, D], axis=1) - R_INF)))
    return H, resid


def icp_infield_norubber(home, f1, f3, arc, iters=6):
    """Solve WITHOUT the detected rubber: home + 2 foul lines + infield circle + the two
    foul/arc corners. Used to APPROXIMATE the rubber (project world (0,D) through this H)."""
    l1, l3 = line_homog(home, f1 - home), line_homog(home, f3 - home)
    t = (D + np.sqrt(max(2 * R_INF ** 2 - D ** 2, 0.0))) / 2.0
    i1 = foul_arc_intersection(home, f1 - home, arc); i3 = foul_arc_intersection(home, f3 - home, arc)
    base_ip = np.array([home, i1, i3]); base_wp = np.array([[0, 0], [t, t], [-t, t]], float)
    n = len(arc); seed = np.c_[R_INF * np.cos(np.linspace(0, np.pi, n)), D + R_INF * np.sin(np.linspace(0, np.pi, n))]
    H = solve_H(np.vstack([base_ip, arc]), np.vstack([base_wp, seed]), [l1, l3], WLD_LINES)
    phis = np.linspace(0, np.pi, 90); wc = np.c_[R_INF * np.cos(phis), D + R_INF * np.sin(phis)]
    for _ in range(iters):
        proj = (H @ np.c_[wc, np.ones(len(wc))].T).T; proj = proj[:, :2] / proj[:, 2:3]
        ip, wp = list(base_ip), list(base_wp)
        for wci, pp in zip(wc, proj):
            j = int(np.argmin(np.linalg.norm(arc - pp, axis=1)))
            if np.linalg.norm(arc[j] - pp) < 60:
                ip.append(arc[j]); wp.append(wci)
        H = solve_H(np.array(ip), np.array(wp), [l1, l3], WLD_LINES)
    return H


def W2I(H, X, Y):
    p = H @ [X, Y, 1]; return int(p[0] / p[2]), int(p[1] / p[2])


def draw(img, H, det, resid):
    home, f1, f3, rL, rR, arc = det
    # feet grid
    for Yv in range(0, 81, 10):
        pts = [W2I(H, X, Yv) for X in np.linspace(-70, 70, 141)]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (70, 150, 170), 1, cv2.LINE_AA)
    for Xv in range(-70, 71, 10):
        pts = [W2I(H, Xv, Yv) for Yv in np.linspace(0, 80, 81)]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (150, 150, 70), 1, cv2.LINE_AA)
    # recovered 50ft infield circle (should sit on the arc)
    th = np.linspace(0, 2 * np.pi, 120); pts = [W2I(H, R_INF * np.cos(t), D + R_INF * np.sin(t)) for t in th]
    for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.line(img, tuple(np.int32(home)), tuple(np.int32(f1)), (255, 0, 255), 3)
    cv2.line(img, tuple(np.int32(home)), tuple(np.int32(f3)), (255, 255, 0), 3)
    for a in arc: cv2.circle(img, tuple(np.int32(a)), 4, (0, 255, 255), -1)
    # the two foul-line / infield-circle intersection corners (the wide anchors)
    for ii, c in ((foul_arc_intersection(home, f1 - home, arc), (255, 0, 255)),
                  (foul_arc_intersection(home, f3 - home, arc), (255, 255, 0))):
        cv2.circle(img, tuple(np.int32(ii)), 12, c, -1); cv2.circle(img, tuple(np.int32(ii)), 15, (255, 255, 255), 2)
    cv2.circle(img, tuple(np.int32(home)), 9, (0, 0, 255), -1)
    for r in (rL, rR): cv2.circle(img, tuple(np.int32(r)), 7, (0, 230, 0), -1)
    cond = np.linalg.cond(H)
    cv2.rectangle(img, (0, 0), (img.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(img, f"PnP homography  home+fouls+rubber+50ft circle+corners   arc fit {resid:.1f}ft   cond {cond:.0e}",
                (12, 36), cv2.FONT_HERSHEY_SIMPLEX, .72, (255, 255, 255), 2)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "drone_video/oct13_pnp.mp4"
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    foul, rub, inf = YOLO(FOUL), YOLO(RUB), YOLO(INF)
    cap = cv2.VideoCapture(VIDEO); W, H = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 25
    vw = cv2.VideoWriter(out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (W, H))
    vf = 0; solved = 0; shown = 0; resids = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if vf % step == 0:
            shown += 1
            fok, _ = framing_status(mask_full(inf(img, verbose=False, imgsz=960)[0], W, H), W, H)
            det = detect(foul, rub, inf, img, W, H) if fok else None
            if det is not None:
                try:
                    Hh, resid = icp_infield(*det)
                    if np.isfinite(Hh).all() and resid < 25:
                        draw(img, Hh, det, resid); solved += 1; resids.append(resid)
                    else:
                        cv2.putText(img, "solve rejected", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
                except Exception as e:
                    cv2.putText(img, "solve error", (12, 90), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
            else:
                cv2.rectangle(img, (0, 0), (W, 54), (0, 0, 0), -1)
                cv2.putText(img, "PnP homography  -  waiting for home+rubber+arc+framing", (12, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, .72, (150, 150, 150), 2)
            vw.write(img)
        vf += 1
    cap.release(); vw.release()
    subprocess.run(["ffmpeg", "-y", "-i", out + ".tmp.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", out], capture_output=True)
    os.remove(out + ".tmp.mp4")
    r = np.array(resids) if resids else np.array([np.nan])
    print(f"solved {solved}/{shown} shown | infield-circle fit: median {np.nanmedian(r):.1f} ft "
          f"mean {np.nanmean(r):.1f} ft -> {out}", flush=True)


if __name__ == "__main__":
    main()
