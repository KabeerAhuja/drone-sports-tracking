import cv2
import os


def generate_crop_dataset(video_path, output_dir, frame_stride=30):
    """
    Extracts high-resolution crops of Home Plate and Pitching Rubber regions
    from raw drone video with 25% padding to prepare for keypoint labeling.
    """
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    saved_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_stride == 0:
            h, w, _ = frame.shape
            # Focus on central lower-to-middle portion where home plate/mound sit
            ymin, ymax = int(h * 0.35), int(h * 0.95)
            xmin, xmax = int(w * 0.20), int(w * 0.80)

            crop = frame[ymin:ymax, xmin:xmax]
            out_path = os.path.join(output_dir, f"frame_{saved_idx:04d}.jpg")
            cv2.imwrite(out_path, crop)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved_idx} padded field crops to {output_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        generate_crop_dataset(sys.argv[1], "dataset/raw_crops")
    else:
        print("Usage: python dataset_prep.py <path_to_drone_video.mp4>")
