# BUILD_SPEC.md: Drone Baseball Field & Player Tracker

## 1. Executive Summary & Goal
Build an end-to-end Python computer vision pipeline that takes a 4K drone video stream from a **DJI Mini 3 (DJI O2 vision system)** positioned in the outfield facing home plate (at ~50 ft altitude), detects key field landmarks using a fine-tuned **YOLOv11-Pose** model, solves the camera pose via **Perspective-n-Point-and-Line (PnPL)**, constructs a planar ground Homography Matrix $H$, and projects player foot locations from 2D pixels to real-world ground coordinates $(X, Y)$ measured in feet relative to Home Plate.

---

## 2. Hardware Profile & Field Geometry

### Camera Optics: DJI Mini 3 (DJI O2 Engine)
* **Sensor:** 1/1.3-inch CMOS ($3840 \times 2160$ 4K Video Mode)
* **Field of View (FOV):** $82.1^\circ$ (Full-Frame Equivalent Focal Length: $24\text{ mm}$)
* **Distortion Profile:** Mild barrel distortion; pre-processing requires distortion coefficient calibration ($k_1, k_2, p_1, p_2$).

### Coordinate System
* **World Origin $(0, 0, 0)$:** Front tip of Home Plate.
* **$+X$-axis:** Extending towards 1st Base (Right side of field).
* **$-X$-axis:** Extending towards 3rd Base (Left side of field).
* **$+Y$-axis:** Extending along the center line towards Pitcher's Mound / Outfield (Forward).
* **$Z$-axis:** Height above ground ($Z=0$ on field surface).

### Standard 3D Landmark Schema (in Feet)

| Keypoint Index | Landmark Name | Real-World $X$ (ft) | Real-World $Y$ (ft) | Real-World $Z$ (ft) |
| :---: | :--- | :---: | :---: | :---: |
| **0** | Home Plate: Front Tip | `0.0` | `0.0` | `0.0` |
| **1** | Home Plate: Back-Left Corner (facing outfield) | `-0.708` | `1.417` | `0.0` |
| **2** | Home Plate: Back-Right Corner (facing outfield) | `0.708` | `1.417` | `0.0` |
| **3** | Pitching Rubber: Front-Left Corner | `-1.000` | `60.500` | `0.0` |
| **4** | Pitching Rubber: Front-Right Corner | `1.000` | `60.500` | `0.0` |
| **5** | 1st Base Foul Line Keypoint (Batter's Box outer intersection) | `3.000` | `3.000` | `0.0` |
| **6** | 3rd Base Foul Line Keypoint (Batter's Box outer intersection) | `-3.000` | `3.000` | `0.0` |

---

## 3. Mathematical Pipeline & Homography Derivation

1. **Undistort Frame:** Rectify camera lens warping using camera matrix $K$ and distortion coefficients vector `dist`.
2. **Keypoint Inference:** Run fine-tuned YOLOv11-Pose to output pixel coordinates $(u_i, v_i)$ for keypoints $0 \dots 6$.
3. **PnPL Pose Estimation:** Pass 3D object points $(X, Y, Z=0)$, 2D pixel coordinates $(u, v)$, and $K$ matrix to `cv2.solvePnP()`. This solves for camera rotation matrix $R = [\mathbf{r_1} \quad \mathbf{r_2} \quad \mathbf{r_3}]$ and translation vector $\mathbf{t}$.
4. **Homography Reconstruction:** Because ground landmarks lie on $Z=0$, drop vector $\mathbf{r_3}$ and compute:
   $$H = K \cdot \begin{bmatrix} \mathbf{r_1} & \mathbf{r_2} & \mathbf{t} \end{bmatrix}$$
   Normalize matrix: $H = \frac{H}{H_{3,3}}$.
5. **Coordinate Projection:** For player bottom-center foot coordinate $[u_{\text{feet}}, v_{\text{feet}}, 1]^T$:
   $$\begin{bmatrix} X_{\text{temp}} \\ Y_{\text{temp}} \\ Z_{\text{temp}} \end{bmatrix} = H^{-1} \begin{bmatrix} u_{\text{feet}} \\ v_{\text{feet}} \\ 1 \end{bmatrix}$$
   $$X_{\text{field}} = \frac{X_{\text{temp}}}{Z_{\text{temp}}}, \quad Y_{\text{field}} = \frac{Y_{\text{temp}}}{Z_{\text{temp}}}$$

---

## 4. Repository Directory Layout

```text
drone_field_tracker/
│
├── config.py             # Hardware parameters, 3D field coordinates, camera K matrix
├── dataset_prep.py       # Auto-cropping script to generate cropped training images
├── train_pose.py         # YOLOv11-Pose fine-tuning pipeline
├── pnp_homography.py     # PnPL Pose solver & ground projection matrix generator
├── main_tracker.py       # End-to-end video inference & ground mapping pipeline
└── field_landmarks.yaml  # Ultralytics dataset configuration file
```

---

## 5. Execution Workflow for Building

1. **Extract Crops for Labeling:**
   ```bash
   python dataset_prep.py your_dji_mini3_video.mp4
   ```

2. **Annotate Dataset:**
   Label 500 cropped images in Roboflow/CVAT using the 7-keypoint schema defined in `config.py` and export in YOLO Pose format to `./dataset`.

3. **Train Pose Model:**
   ```bash
   python train_pose.py
   ```

4. **Run Live Video Tracker:**
   ```bash
   python main_tracker.py your_dji_mini3_video.mp4 runs/pose/dji_mini3_landmark_detector/weights/best.pt
   ```
