"""
SAM2 multi-object tracker for baseball field landmark cropping.

Tracks TWO objects as independent SAM2 "threads" (object IDs):
    obj_id 1  ->  home plate
    obj_id 2  ->  pitcher's plate (the pitching rubber)

SAM2 propagates BOTH masks across the whole clip in a single pass (this is more
efficient than two OS threads and keeps each object's memory bank separate), and
each object gets its own output stream.

Pipeline:
  1. Extract frames from the drone video into a JPEG sequence (SAM2 needs a
     numbered frame folder).
  2. On frame 0, click home plate (1st click) then the pitcher's plate (2nd
     click) to seed each track -- or run headless with --home u,v --rubber u,v.
  3. SAM2 propagates both masks across every extracted frame.
  4. Each frame's masks become padded bounding boxes and get saved as crops:
        dataset/crops/home_plate/frame_XXXXX.jpg       (thread 1)
        dataset/crops/pitchers_plate/frame_XXXXX.jpg   (thread 2)
        dataset/crops/field/frame_XXXXX.jpg            (union of both boxes ->
                                                        label the 7 keypoints on
                                                        THIS one, since a pose
                                                        instance needs plate +
                                                        rubber in the same image)

Install (SAM2 needs torch >= 2.5.1):
    pip install -U torch torchvision
    pip install "git+https://github.com/facebookresearch/sam2.git"

Example:
    python sam2_tracker.py your_dji_mini3_video.mp4 --stride 15 --overlay
    python sam2_tracker.py clip.mp4 --home 1920,1170 --rubber 1920,1080   # headless
"""
import os
import glob
import argparse
from contextlib import nullcontext

import numpy as np
import cv2

# obj_id -> output folder name / label
OBJECTS = {1: "home_plate", 2: "pitchers_plate"}
OBJECT_COLORS = {1: (0, 255, 0), 2: (0, 165, 255)}  # BGR: home=green, rubber=orange


def extract_frames(video_path, frames_dir, stride):
    """Extract every `stride`-th frame as zero-padded JPEGs SAM2 can index."""
    os.makedirs(frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    frame_idx = saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % stride == 0:
            cv2.imwrite(os.path.join(frames_dir, f"{saved:05d}.jpg"), frame)
            saved += 1
        frame_idx += 1
    cap.release()
    print(f"Extracted {saved} frames (stride {stride}) -> {frames_dir}")
    return saved


def pick_points(first_frame):
    """Interactive click: home plate, then pitcher's plate. Returns {1:(x,y), 2:(x,y)}."""
    h, w = first_frame.shape[:2]
    scale = min(1.0, 1280.0 / w)
    disp = cv2.resize(first_frame, (int(w * scale), int(h * scale)))
    clicks = []
    labels = ["HOME PLATE", "PITCHER'S PLATE (rubber)"]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x / scale, y / scale))
            cv2.circle(disp, (x, y), 6, OBJECT_COLORS[len(clicks)], -1)

    cv2.namedWindow("seed")
    cv2.setMouseCallback("seed", on_mouse)
    print("Click HOME PLATE, then PITCHER'S PLATE. Press any key when both are set (ESC to abort).")
    while True:
        view = disp.copy()
        if len(clicks) < 2:
            cv2.putText(view, f"Click: {labels[len(clicks)]}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        else:
            cv2.putText(view, "Press any key to start tracking", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("seed", view)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.destroyWindow("seed")
            raise SystemExit("Aborted at seeding.")
        if len(clicks) == 2 and k != 255:
            break
    cv2.destroyWindow("seed")
    return {1: clicks[0], 2: clicks[1]}


def mask_to_bbox(mask, pad, W, H):
    """Boolean HxW mask -> padded (x1,y1,x2,y2) clipped to the frame, or None if empty."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return (max(0, x1 - px), max(0, y1 - py),
            min(W - 1, x2 + px), min(H - 1, y2 + py))


def union_bbox(boxes, pad, W, H):
    """Union of several boxes with extra padding, so the batter's-box points between
    the plates are included in the field crop."""
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    return (max(0, x1 - px), max(0, y1 - py),
            min(W - 1, x2 + px), min(H - 1, y2 + py))


def save_crop(frame, box, path):
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size:
        cv2.imwrite(path, crop)


def parse_args():
    ap = argparse.ArgumentParser(description="Track home plate + pitcher's plate with SAM2 and crop.")
    ap.add_argument("video", help="path to drone video")
    ap.add_argument("--frames-dir", default="dataset/frames")
    ap.add_argument("--out-dir", default="dataset/crops")
    ap.add_argument("--stride", type=int, default=15, help="extract every Nth video frame (default 15)")
    ap.add_argument("--pad", type=float, default=0.25, help="per-object box padding fraction")
    ap.add_argument("--union-pad", type=float, default=0.15, help="extra padding on the union crop")
    ap.add_argument("--model", default="facebook/sam2.1-hiera-small",
                    help="HF model id (…-tiny is faster on CPU, …-large is more accurate)")
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                    help="default: cuda if available else cpu. MPS is experimental for SAM2 video.")
    ap.add_argument("--home", default=None, help="headless seed 'u,v' for home plate")
    ap.add_argument("--rubber", default=None, help="headless seed 'u,v' for pitcher's plate")
    ap.add_argument("--crop-mode", choices=["both", "union", "separate"], default="both")
    ap.add_argument("--overlay", action="store_true", help="also save mask overlays for QA")
    ap.add_argument("--skip-extract", action="store_true", help="reuse existing --frames-dir")
    return ap.parse_args()


def main():
    args = parse_args()

    try:
        import torch
        from sam2.sam2_video_predictor import SAM2VideoPredictor
    except ImportError as e:
        raise SystemExit(
            f"Missing dependency ({e}). Install with:\n"
            "  pip install -U torch torchvision\n"
            '  pip install "git+https://github.com/facebookresearch/sam2.git"'
        )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "mps":
        print("WARNING: SAM2 video tracking on MPS is experimental and may produce degraded masks.")
    print(f"Using device: {device}")

    # 1. frames
    if not args.skip_extract:
        extract_frames(args.video, args.frames_dir, args.stride)
    frame_files = sorted(glob.glob(os.path.join(args.frames_dir, "*.jpg")))
    if not frame_files:
        raise SystemExit(f"No frames found in {args.frames_dir}")
    first_frame = cv2.imread(frame_files[0])
    H, W = first_frame.shape[:2]

    # 2. seed points (one per object -> one track "thread" each)
    if args.home and args.rubber:
        seeds = {1: tuple(map(float, args.home.split(","))),
                 2: tuple(map(float, args.rubber.split(",")))}
    else:
        seeds = pick_points(first_frame)
    print("Seeds:", {OBJECTS[k]: tuple(round(c, 1) for c in v) for k, v in seeds.items()})

    # output folders
    for name in list(OBJECTS.values()) + ["field"] + (["overlay"] if args.overlay else []):
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)

    # 3. SAM2 multi-object tracking
    predictor = SAM2VideoPredictor.from_pretrained(args.model, device=device)
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if device == "cuda" else nullcontext())

    with torch.inference_mode(), autocast:
        state = predictor.init_state(
            video_path=args.frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=(device == "cuda"),
        )
        # seed each object as its own track
        for oid, (x, y) in seeds.items():
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=oid,
                points=np.array([[x, y]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),  # 1 = positive (foreground)
            )

        processed = lost = 0
        for f_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
            frame = cv2.imread(frame_files[f_idx])
            overlay = frame.copy() if args.overlay else None
            boxes = {}

            for i, oid in enumerate(obj_ids):
                mask = (mask_logits[i, 0] > 0.0).cpu().numpy()  # HxW bool, at frame resolution
                box = mask_to_bbox(mask, args.pad, W, H)
                boxes[oid] = box
                if box is None:
                    lost += 1
                    continue
                if args.crop_mode in ("both", "separate"):
                    save_crop(frame, box,
                              os.path.join(args.out_dir, OBJECTS[oid], f"frame_{f_idx:05d}.jpg"))
                if overlay is not None:
                    c = OBJECT_COLORS[oid]
                    overlay[mask] = (0.5 * np.array(c) + 0.5 * overlay[mask]).astype(np.uint8)
                    cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), c, 2)

            if args.crop_mode in ("both", "union"):
                ub = union_bbox(list(boxes.values()), args.union_pad, W, H)
                if ub:
                    save_crop(frame, ub,
                              os.path.join(args.out_dir, "field", f"frame_{f_idx:05d}.jpg"))

            if overlay is not None:
                cv2.imwrite(os.path.join(args.out_dir, "overlay", f"frame_{f_idx:05d}.jpg"), overlay)
            processed += 1

    print(f"\nDone. Processed {processed} frames ({lost} object-frames had no mask).")
    print(f"  {args.out_dir}/home_plate/       thread 1 (home plate crops)")
    print(f"  {args.out_dir}/pitchers_plate/   thread 2 (pitcher's plate crops)")
    print(f"  {args.out_dir}/field/            union crop -> label 7 keypoints here")
    if args.overlay:
        print(f"  {args.out_dir}/overlay/          mask QA -- check tracking before labeling")


if __name__ == "__main__":
    main()
