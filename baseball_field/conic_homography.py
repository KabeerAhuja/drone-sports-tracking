"""
Conic-constrained homography test. A world circle projects to an image ellipse;
we fit the ellipse, then solve H (with home + foul lines + rubber) so the world
circle maps onto that ellipse (ICP over circle<->ellipse correspondence). This
supplies the lateral scale the centerline features lack.

Configs compared: (A) mound circle only, (B) outfield dirt/grass arc only,
(C) both. Reports cond / reprojection / circle-fit residual and overlays a
real-feet grid + the recovered circles.

  python conic_homography.py <out_dir> [frame ...]
"""
import sys, glob
import numpy as np, cv2
from ultralytics import YOLO
from pnpl_homography import solve_H, reproj_err, detect, WLD_LINES

D = 45.93              # 14 m, measured home->rubber (pitching distance)
MOUND_R = 8.0          # fastpitch softball pitching circle radius (ft), if applicable


def sample_ellipse(el, n=48):
    (cx, cy), (MA, ma), ang = el
    th = np.deg2rad(ang); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = []
    for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
        p = R @ [MA / 2 * np.cos(t), ma / 2 * np.sin(t)]
        out.append([cx + p[0], cy + p[1]])
    return np.array(out)


def seg_mound(img, rubber_img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 70, 70), (14, 255, 255)) | cv2.inRange(hsv, (165, 70, 70), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    num, lbl, st, cent = cv2.connectedComponentsWithStats(m)
    best, bd = None, 1e9
    for i in range(1, num):
        if st[i, cv2.CC_STAT_AREA] < 150:
            continue
        d = np.linalg.norm(cent[i] - rubber_img)
        if d < bd:
            bd, best = d, i
    if best is None:
        return None
    cnt, _ = cv2.findContours((lbl == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=cv2.contourArea).reshape(-1, 2)
    return (cv2.fitEllipse(c.astype(np.int32)), sample_ellipse(cv2.fitEllipse(c.astype(np.int32)))) if len(c) >= 20 else None


def seg_dirt_arc(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 40, 60), (30, 210, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    num, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if num <= 1:
        return None
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cnt, _ = cv2.findContours((lbl == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=cv2.contourArea).reshape(-1, 2)
    if len(c) < 40:
        return None
    return cv2.fitEllipse(c.astype(np.int32)), sample_ellipse(cv2.fitEllipse(c.astype(np.int32)), 60)


def icp_conic(det, circles, iters=8):
    """circles: list of dict{center_w, radius_w(None=fit), ep(image ellipse pts)}."""
    home, rL, rR, l1, l3 = det
    base_ip, base_wp = [home, rL, rR], [[0, 0], [-1, D], [1, D]]
    ip, wp = list(base_ip), list(base_wp)
    for cc in circles:                                   # rough init: ellipse extremes -> center +/- r
        r = cc["radius_w"] or 20.0
        ep = cc["ep"]; lm, rm = ep[np.argmin(ep[:, 0])], ep[np.argmax(ep[:, 0])]
        ip += [lm, rm]; wp += [[cc["center_w"][0] - r, cc["center_w"][1]], [cc["center_w"][0] + r, cc["center_w"][1]]]
    H = solve_H(np.array(ip), np.array(wp), [l1, l3], WLD_LINES)
    radii = [cc["radius_w"] for cc in circles]
    for _ in range(iters):
        ip, wp = list(base_ip), list(base_wp)
        for k, cc in enumerate(circles):
            cw, ep = np.array(cc["center_w"]), cc["ep"]
            Hinv = np.linalg.pinv(H)
            w = np.array([(Hinv @ [u, v, 1])[:2] / (Hinv @ [u, v, 1])[2] for u, v in ep])
            r = radii[k] if radii[k] else float(np.median(np.linalg.norm(w - cw, axis=1)))
            radii[k] = r
            th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            wc = np.c_[cw[0] + r * np.cos(th), cw[1] + r * np.sin(th)]
            proj = np.array([(H @ [x, y, 1]) for x, y in wc]); proj = proj[:, :2] / proj[:, 2:3]
            for pwc, pp in zip(wc, proj):
                j = int(np.argmin(np.linalg.norm(ep - pp, axis=1)))
                wp.append(list(pwc)); ip.append(list(ep[j]))
        H = solve_H(np.array(ip), np.array(wp), [l1, l3], WLD_LINES)
    # circle residual: how well ellipse pts sit on the world circle
    res = []
    for k, cc in enumerate(circles):
        cw = np.array(cc["center_w"]); Hinv = np.linalg.pinv(H)
        w = np.array([(Hinv @ [u, v, 1])[:2] / (Hinv @ [u, v, 1])[2] for u, v in cc["ep"]])
        res.append(float(np.mean(np.abs(np.linalg.norm(w - cw, axis=1) - radii[k]))))
    return H, radii, res


def overlay(img, H, circles, radii, title):
    def W2I(X, Y): p = H @ [X, Y, 1]; return int(p[0] / p[2]), int(p[1] / p[2])
    for Y in range(0, 71, 10):
        pts = [W2I(X, Y) for X in np.linspace(-60, 60, 121)]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (0, 200, 255), 1)
    for X in range(-60, 61, 10):
        pts = [W2I(X, Y) for Y in np.linspace(0, 70, 71)]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (200, 200, 0), 1)
    for cc, r in zip(circles, radii):
        th = np.linspace(0, 2 * np.pi, 80); cw = cc["center_w"]
        pts = [W2I(cw[0] + r * np.cos(t), cw[1] + r * np.sin(t)) for t in th]
        for a, b in zip(pts, pts[1:]): cv2.line(img, a, b, (0, 0, 255), 2)
    cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
    return img


def main():
    out = sys.argv[1]
    seg = YOLO(glob.glob("runs/**/field_seg/**/best.pt", recursive=True)[0])
    rub = YOLO(glob.glob("runs/**/field_rubber/**/best.pt", recursive=True)[0])
    frames = [int(x) for x in sys.argv[2:]] or [100]
    for fn in frames:
        fp = f".sam2_work/frames/{fn:05d}.jpg"
        det = detect(seg, rub, fp)
        if det is None:
            print(f"frame {fn}: incomplete detection"); continue
        home, rL, rR, l1, l3 = det
        img0 = cv2.imread(fp)
        mound = seg_mound(img0, (rL + rR) / 2)
        arc = seg_dirt_arc(img0)
        print(f"\n=== frame {fn} ===  mound={'yes' if mound else 'NO'}  arc={'yes' if arc else 'NO'}")
        configs = {}
        if mound:
            configs["A mound"] = [{"center_w": (0, D), "radius_w": MOUND_R, "ep": mound[1]}]
        if arc:
            configs["B arc"] = [{"center_w": (0, D), "radius_w": None, "ep": arc[1]}]
        if mound and arc:
            configs["C both"] = [{"center_w": (0, D), "radius_w": MOUND_R, "ep": mound[1]},
                                 {"center_w": (0, D), "radius_w": None, "ep": arc[1]}]
        tiles = []
        for name, circ in configs.items():
            H, radii, res = icp_conic(det, circ)
            ip = np.array([home, rL, rR]); wp = np.array([[0, 0], [-1, D], [1, D]])
            print(f"  {name:9s}: cond {np.linalg.cond(H):.1e} | reproj {reproj_err(H, ip, wp):5.2f}px "
                  f"| circle-resid {[round(x,2) for x in res]} | fit radii {[round(r,1) for r in radii]} ft")
            tiles.append(overlay(cv2.imread(fp), H, circ, radii, f"f{fn} {name}"))
        if tiles:
            while len(tiles) < 3: tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(f"{out}/conic_{fn}.jpg", cv2.vconcat([cv2.resize(t, (960, 540)) for t in tiles]))
            print(f"  wrote conic_{fn}.jpg")


if __name__ == "__main__":
    main()
