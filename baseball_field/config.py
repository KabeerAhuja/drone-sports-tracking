import numpy as np

# Camera Calibration Settings (DJI Mini 3 / O2 - 4K Video Mode)
# Replace with exact OpenCV checkerboard calibration outputs if available.
# Default parameters based on 24mm equivalent lens at 3840x2160 resolution.
CAMERA_MATRIX = np.array([
    [3100.0,    0.0, 1920.0],
    [   0.0, 3100.0, 1080.0],
    [   0.0,    0.0,    1.0]
], dtype=np.float32)

DISTORTION_COEFFICIENTS = np.array([-0.08, 0.01, 0.0, 0.0, 0.0], dtype=np.float32)

# Standard 3D Field Coordinates (Units: Feet, Origin = Front Tip of Home Plate)
FIELD_3D_POINTS = np.array([
    [ 0.000,  0.000, 0.0],  # 0: Home Plate Front Tip
    [-0.708,  1.417, 0.0],  # 1: Home Plate Back-Left (Facing Outfield)
    [ 0.708,  1.417, 0.0],  # 2: Home Plate Back-Right (Facing Outfield)
    [-1.000, 60.500, 0.0],  # 3: Pitching Rubber Front-Left
    [ 1.000, 60.500, 0.0],  # 4: Pitching Rubber Front-Right
    [ 3.000,  3.000, 0.0],  # 5: 1st Base Line Keypoint
    [-3.000,  3.000, 0.0]   # 6: 3rd Base Line Keypoint
], dtype=np.float32)
