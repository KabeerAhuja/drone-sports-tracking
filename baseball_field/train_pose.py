from ultralytics import YOLO


def train_custom_pose_model():
    # Load pretrained YOLOv11 small pose weights
    model = YOLO("yolo11s-pose.pt")

    # Fine-tune model on custom keypoints
    results = model.train(
        data="field_landmarks.yaml",
        epochs=150,
        imgsz=1280,
        batch=8,
        device=0,            # Set to 'cpu' if CUDA GPU is unavailable
        degrees=15.0,        # Data Augmentations: Rotation
        scale=0.3,           # Scale shifts
        perspective=0.001,   # Perspective transforms simulating tilt variation
        fliplr=0.0,          # DO NOT flip horizontally (preserves 1st/3rd base orientation)
        project="runs/pose",
        name="dji_mini3_landmark_detector"
    )
    return results


if __name__ == "__main__":
    train_custom_pose_model()
