import cv2
import numpy as np


class FieldHomographySolver:
    def __init__(self, camera_matrix, dist_coeffs, field_3d_points):
        self.K = camera_matrix
        self.dist = dist_coeffs
        self.obj_pts = field_3d_points

    def compute_homography(self, detected_pixel_kpts):
        """
        Takes detected (u, v) pixel coordinates for the 7 field keypoints,
        solves PnPL, and computes ground homography H.
        """
        if len(detected_pixel_kpts) != 7:
            return None

        img_pts = np.array(detected_pixel_kpts, dtype=np.float32)

        # Solve Perspective-n-Point
        success, rvec, tvec = cv2.solvePnP(
            self.obj_pts,
            img_pts,
            self.K,
            self.dist,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        # Convert Rotation Vector to 3x3 Matrix
        R, _ = cv2.Rodrigues(rvec)

        # Extract X and Y translation columns (ignore Z for 2D ground plane)
        r1 = R[:, 0]
        r2 = R[:, 1]
        t = tvec.reshape(3)

        # Build planar projection matrix H = K * [r1 | r2 | t]
        M = np.column_stack((r1, r2, t))
        H = self.K @ M

        # Normalize matrix
        H = H / H[2, 2]
        return H

    @staticmethod
    def pixel_to_field_feet(H, pixel_uv):
        """
        Transforms image pixel coordinate (u, v) into Real-World Field (X, Y) in feet.
        """
        u, v = pixel_uv
        px_vec = np.array([u, v, 1.0], dtype=np.float32)

        # Multiply by Inverse Homography Matrix
        H_inv = np.linalg.inv(H)
        world_vec = H_inv @ px_vec

        # Scale by Homogeneous Factor Z
        X_feet = world_vec[0] / world_vec[2]
        Y_feet = world_vec[1] / world_vec[2]

        return float(X_feet), float(Y_feet)
