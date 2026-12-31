import cv2
import numpy as np
from ultralytics import YOLO
from config import CAMERA_MATRIX, DISTORTION_COEFFICIENTS, FIELD_3D_POINTS
from pnp_homography import FieldHomographySolver


def run_pipeline(video_path, landmark_model_path, player_model_path="yolo11m.pt"):
    # Load Models
    landmark_model = YOLO(landmark_model_path)
    player_model = YOLO(player_model_path)  # Pretrained YOLOv11 detector

    solver = FieldHomographySolver(CAMERA_MATRIX, DISTORTION_COEFFICIENTS, FIELD_3D_POINTS)

    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Undistort DJI Mini 3 Frame
        undistorted_frame = cv2.undistort(frame, CAMERA_MATRIX, DISTORTION_COEFFICIENTS)

        # 2. Detect Field Landmark Keypoints
        lm_results = landmark_model(undistorted_frame, verbose=False)[0]

        kpts_obj = lm_results.keypoints
        if kpts_obj is not None and kpts_obj.xy is not None and len(kpts_obj.xy) > 0:
            # Extract top landmark detection keypoint tensor (7, 2)
            kpts = kpts_obj.xy[0].cpu().numpy()

            # 3. Compute Ground Homography Matrix (needs all 7 landmarks)
            if kpts.shape[0] == 7:
                H = solver.compute_homography(kpts)

                if H is not None:
                    # 4. Detect Players (Class 0 = Person)
                    player_results = player_model(
                        undistorted_frame, classes=[0], verbose=False
                    )[0]

                    for box in player_results.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = box

                        # Bottom-center of bounding box represents player feet on the ground
                        u_feet = (x1 + x2) / 2.0
                        v_feet = y2

                        # 5. Project to Real-World Field Coordinates (Feet)
                        X_ft, Y_ft = solver.pixel_to_field_feet(H, (u_feet, v_feet))

                        # Visual Overlay
                        cv2.rectangle(
                            undistorted_frame,
                            (int(x1), int(y1)), (int(x2), int(y2)),
                            (0, 255, 0), 2
                        )
                        cv2.putText(
                            undistorted_frame,
                            f"X: {X_ft:.1f}ft, Y: {Y_ft:.1f}ft",
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2
                        )

        cv2.imshow("DJI Mini 3 Drone Field Tracking", undistorted_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2:
        run_pipeline(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python main_tracker.py <input_video.mp4> <path_to_landmark_model.pt>")
