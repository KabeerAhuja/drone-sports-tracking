"""
STREAM 2: line-based (PnPL) homography for the field.

Builds the world->image homography H from 5 correspondences on a frame:
  - home plate    world (0,0)          <- intersection of the two foul lines
  - rubber_L/R    world (-1,D)/(+1,D)  <- rubber is 24" wide, so +/-1 ft
  - foul line 1b  world line X=Y  [1,-1,0]
  - foul line 3b  world line X=-Y [1, 1,0]
D (pitching distance) is unknown; we search the D that minimizes reprojection
error, using the rubber's known 2-ft width as the scale anchor. The recovered D
IS the field's pitching distance; the residual is the validation.

Uses a normalized point+line DLT. Includes a synthetic self-test.
"""
import sys, glob
import numpy as np, cv2


def norm_T(pts):
    c = pts.mean(0); d = np.sqrt(((pts - c) ** 2).sum(1)).mean(); s = np.sqrt(2) / (d + 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def solve_H(img_pts, wld_pts, img_lines, wld_lines, pt_w=None, line_w=None):
    """pt_w / line_w: optional per-correspondence weights (default 1). Higher weight = the
    solve trusts that correspondence more (least-squares row scaled by sqrt(weight))."""
    Ti, Tw = norm_T(img_pts), norm_T(wld_pts)
    ip = (Ti @ np.c_[img_pts, np.ones(len(img_pts))].T).T
    wp = (Tw @ np.c_[wld_pts, np.ones(len(wld_pts))].T).T
    il = [np.linalg.inv(Ti).T @ l for l in img_lines]
    wl = [np.linalg.inv(Tw).T @ l for l in wld_lines]
    pt_w = [1.0] * len(ip) if pt_w is None else pt_w
    line_w = [1.0] * len(il) if line_w is None else line_w
    A = []
    for (u, v, _), (x, y, _), wgt in zip(ip, wp, pt_w):
        s = np.sqrt(max(wgt, 1e-9))
        A.append([s * c for c in [0, 0, 0, -x, -y, -1, v * x, v * y, v]])
        A.append([s * c for c in [x, y, 1, 0, 0, 0, -u * x, -u * y, -u]])
    for (a, b, c), (p, q, r), wgt in zip(il, wl, line_w):
        s = np.sqrt(max(wgt, 1e-9))
        A.append([s * z for z in [0, r * a, -q * a, 0, r * b, -q * b, 0, r * c, -q * c]])
        A.append([s * z for z in [-r * a, 0, p * a, -r * b, 0, p * b, -r * c, 0, p * c]])
    _, _, Vt = np.linalg.svd(np.array(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ti) @ Hn @ Tw
    return H / H[2, 2]


def reproj_err(H, img_pts, wld_pts):
    e = []
    for (x, y), (u, v) in zip(wld_pts, img_pts):
        p = H @ [x, y, 1]; p = p[:2] / p[2]; e.append(np.hypot(p[0] - u, p[1] - v))
    return float(np.mean(e))


# ===================== FIELD COORDINATE CONVENTION (canonical) =====================
#   HOME PLATE = (0, 0)
#   +y  -> toward the MOUND / center field   (mound at (0, +D); D ~ 44 ft)   [POSITIVE]
#   +x  -> toward 1st base                    (-x toward 3rd base)
#   foul line 1b : X = Y   ([1,-1,0])         foul line 3b : X = -Y   ([1, 1,0])
#   rubber_L = (-1, D)  [3b/left]   rubber_R = (+1, D)  [1b/right]   (rubber 2 ft wide)
# Every module (conic_homography, rect_mound_homography, render/live HUD) uses THIS internally.
# OUTPUT: the live tool REPORTS player positions with +x toward 3rd base (negates x at output),
#         so reported (x,y): +x -> 3B, -x -> 1B, +y -> mound.
# ===================================================================================
WLD_LINES = [np.array([1., -1., 0.]), np.array([1., 1., 0.])]  # 1b: X=Y, 3b: X=-Y


def fit_and_solve(home, rL, rR, l1b, l3b, drange=(25, 75, 0.5)):
    """Search D; return (D*, reproj_err_px, H*)."""
    img_pts = np.array([home, rL, rR], float)
    img_lines = [l1b, l3b]
    best = (None, 1e9, None)
    for D in np.arange(*drange):
        wld_pts = np.array([[0, 0], [-1, D], [1, D]], float)
        H = solve_H(img_pts, wld_pts, img_lines, WLD_LINES)
        e = reproj_err(H, img_pts, wld_pts)
        if e < best[1]:
            best = (float(D), e, H)
    return best


def selftest():
    Htrue = np.array([[2.0, 0.3, 400], [0.1, 1.5, 200], [3e-4, 8e-4, 1]])
    D = 46.0
    wp = np.array([[0, 0], [-1, D], [1, D]], float)
    ip = np.array([(Htrue @ [x, y, 1])[:2] / (Htrue @ [x, y, 1])[2] for x, y in wp])
    il = [np.linalg.inv(Htrue).T @ l for l in WLD_LINES]
    H = solve_H(ip, wp, il, WLD_LINES)
    print(f"[selftest] reproj err = {reproj_err(H, ip, wp):.4f} px (should be ~0)")


# ---- detection helpers ----
def fitline(p):
    vx, vy, x0, y0 = cv2.fitLine(np.asarray(p, np.float32), cv2.DIST_L2, 0, .01, .01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def line_homog(pt, d):     # (point,dir) -> homogeneous line [a,b,c], a x + b y + c = 0
    a, b = d[1], -d[0]; c = -(a * pt[0] + b * pt[1]); return np.array([a, b, c], float)


def line_inter(pt1, d1, pt2, d2):
    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    t = np.linalg.solve(A, np.array(pt2) - np.array(pt1)); return np.array(pt1) + d1 * t[0]


def detect(seg, rub, fp):
    rs = seg(fp, verbose=False, imgsz=1280)[0]
    L = {}
    if rs.masks is not None:
        cls = rs.boxes.cls.cpu().numpy(); cf = rs.boxes.conf.cpu().numpy()
        for cl in (0, 1):
            ii = [i for i in range(len(cls)) if int(cls[i]) == cl]
            if ii:
                i = max(ii, key=lambda i: cf[i]); L[cl] = fitline(rs.masks.xy[i])
    if 0 not in L or 1 not in L:
        return None
    home = line_inter(*L[0], *L[1])
    rr = rub(fp, verbose=False, imgsz=1280)[0]
    if rr.keypoints is None or len(rr.keypoints.xy) == 0:
        return None
    kp = rr.keypoints.xy[int(np.argmax(rr.boxes.conf.cpu().numpy()))].cpu().numpy()
    return home, kp[0], kp[1], line_homog(*L[0]), line_homog(*L[1])


def main():
    from ultralytics import YOLO
    selftest()
    seg = YOLO(glob.glob("runs/**/field_seg/**/best.pt", recursive=True)[0])
    rub = YOLO(glob.glob("runs/**/field_rubber/**/best.pt", recursive=True)[0])
    frames = [int(x) for x in sys.argv[1:]] or [66, 100, 140, 184, 207, 256]
    print("\nframe |  recovered D (ft) | reproj err (px)")
    Ds = []
    for fn in frames:
        det = detect(seg, rub, f".sam2_work/frames/{fn:05d}.jpg")
        if det is None:
            print(f"  {fn}: incomplete detection"); continue
        D, e, H = fit_and_solve(*det)
        Ds.append(D)
        print(f"  {fn:4d} |      {D:5.1f}        |    {e:5.1f}")
    if Ds:
        print(f"\nmedian recovered pitching distance: {np.median(Ds):.1f} ft")
        print("(LL/Bronco ~46-50, softball ~43, MLB 60.5)")


if __name__ == "__main__":
    main()
