"""
LIVE FRAMING CHECK for the pilot: is the drone high / overhead enough that the
WHOLE infield dirt circle is in frame? The homography only works when it is.

Rule (from the data): if the infield-dirt mask touches the BOTTOM or SIDE frame
edges, the circle is cut off -> too low / tilted -> climb or tilt the camera down.
If the dirt is fully ringed by grass, framing is GOOD.

  framing_status(inf_mask_full_res, W, H) -> (ok: bool, reason: str)

Demo (draws a GOOD/BAD banner on sample frames):
  python labeling/framing.py <frame ...>
"""
import glob, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from ultralytics import YOLO

EDGE = 0.10        # fraction of an edge that counts as "touching"
AREA = (0.08, 0.40)  # dirt should fill 8-40% of frame (too big = too low)


def framing_status(mask, W, H):
    """mask: full-res 0/1 infield-dirt mask. Returns (ok, reason)."""
    if mask is None or mask.sum() < 50:
        return False, "no infield in view"
    area = mask.sum() / (W * H)
    bot, lft, rgt = mask[-1].mean(), mask[:, 0].mean(), mask[:, -1].mean()
    if bot > EDGE:
        return False, "TOO LOW - dirt runs off the bottom. Climb / tilt camera DOWN"
    if lft > EDGE or rgt > EDGE:
        return False, "OFF-CENTER - dirt runs off the side. Re-center the field"
    if area > AREA[1]:
        return False, "TOO LOW / TOO CLOSE - go higher so the whole circle fits"
    if area < AREA[0]:
        return False, "TOO HIGH / FAR - the infield is tiny"
    return True, "full dirt circle in view"


def mask_full(inf_res, W, H):
    r = inf_res
    if r.masks is None or not len(r.masks):
        return None
    m = (r.masks.data[int(np.argmax(r.boxes.conf.cpu().numpy()))].cpu().numpy() > 0.5).astype(np.uint8)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)


def draw_banner(img, ok, reason):
    H, W = img.shape[:2]
    c = (40, 200, 40) if ok else (0, 0, 235)
    cv2.rectangle(img, (0, 0), (W, 70), c, -1)
    tag = "FRAMING  OK" if ok else "FRAMING  BAD"
    cv2.putText(img, f"{tag}:  {reason}", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return img


def main():
    frames = [int(x) for x in sys.argv[1:]] or [732, 1400, 636, 2100]
    inf = YOLO(glob.glob("runs/**/infield/**/best.pt", recursive=True)[0])
    cap = cv2.VideoCapture("drone_video/raw/oct11_raw.mp4"); W, H = int(cap.get(3)), int(cap.get(4))
    for fr in frames:
        cap.set(1, fr); ok, img = cap.read()
        if not ok:
            continue
        m = mask_full(inf(img, verbose=False, imgsz=960)[0], W, H)
        good, reason = framing_status(m, W, H)
        if m is not None:                                   # tint the dirt so they see what's measured
            img[m > 0] = (0.75 * img[m > 0] + 0.25 * np.array([0, 140, 255])).astype(np.uint8)
        draw_banner(img, good, reason)
        out = f"framing_{fr}.jpg"; cv2.imwrite(out, img)
        print(f"frame {fr}: {'OK ' if good else 'BAD'} - {reason} -> {out}")
    cap.release()


if __name__ == "__main__":
    main()
