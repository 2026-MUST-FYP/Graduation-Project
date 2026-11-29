"""Calibrated stereo in metres; undistortion uses OpenCV, no guessed calibration."""
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    distortion: np.ndarray
    image_size: tuple  # (width, height)

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float).reshape(3, 3)
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)
        self.distortion = np.asarray(self.distortion, dtype=float).reshape(-1)
        self.image_size = tuple(self.image_size)
        if not all(np.isfinite(v).all() for v in (self.K, self.R, self.t, self.distortion)):
            raise ValueError("Calibration must be finite")
        if not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(self.R), 1):
            raise ValueError("R must be a proper rotation")
        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0 or not np.allclose(self.K[2], [0, 0, 1]):
            raise ValueError("Invalid camera intrinsics")
        if len(self.image_size) != 2 or any(int(n) != n or n <= 0 for n in self.image_size):
            raise ValueError("image_size must contain positive integer width/height")

    @property
    def center(self):
        return -self.R.T @ self.t

    @property
    def extrinsic(self):
        return np.column_stack((self.R, self.t))

    def normalized(self, pixel):
        uv = np.asarray(pixel, dtype=float).reshape(1, 1, 2)
        if not np.isfinite(uv).all():
            raise ValueError("Pixel must be finite")
        return cv2.undistortPoints(uv, self.K, self.distortion).reshape(2)

    def project(self, point):
        point = np.asarray(point, dtype=float).reshape(3)
        if not np.isfinite(point).all() or (self.R @ point + self.t)[2] <= 0:
            raise ValueError("Point must be finite and in front of camera")
        rotation, _ = cv2.Rodrigues(self.R)
        pixel, _ = cv2.projectPoints(point.reshape(1, 3), rotation, self.t, self.K, self.distortion)
        return pixel.reshape(2)


def triangulate(left, right, uv_left, uv_right, max_reprojection_px=3., min_ray_angle_deg=.05):
    """Reject degenerate/behind-camera solutions rather than fabricate a 3D point.

    Thresholds are reconstruction choices, not disclosed paper epsilon values.
    Returns (world_point_metres, maximum_reprojection_error_pixels).
    """
    if max_reprojection_px < 0 or min_ray_angle_deg <= 0:
        raise ValueError("Invalid triangulation thresholds")
    if np.linalg.norm(left.center - right.center) < 1e-9:
        raise ValueError("Stereo baseline is zero")
    a, b = left.normalized(uv_left), right.normalized(uv_right)
    ray_a, ray_b = left.R.T @ np.r_[a, 1.], right.R.T @ np.r_[b, 1.]
    cosine = abs(np.dot(ray_a, ray_b) / (np.linalg.norm(ray_a) * np.linalg.norm(ray_b)))
    angle = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
    if angle < min_ray_angle_deg:
        raise ValueError("Triangulation rays nearly parallel")
    homogeneous = cv2.triangulatePoints(left.extrinsic, right.extrinsic, a[:, None], b[:, None])[:, 0]
    if abs(homogeneous[3]) < 1e-12:
        raise ValueError("Point at infinity")
    point = homogeneous[:3] / homogeneous[3]
    error = max(np.linalg.norm(left.project(point) - uv_left), np.linalg.norm(right.project(point) - uv_right))
    if not np.isfinite(error) or error > max_reprojection_px:
        raise ValueError("Stereo reprojection residual too large")
    return point, float(error)


def crop_roi(center, image_size, size=640):
    """Return integer [x0,y0,x1,y1], clipped by translating (not shrinking) ROI.

    For smaller images use the entire available dimension. Pixels are in the
    ORIGINAL image frame, never in the detector's letterboxed frame.
    """
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all() or size <= 0:
        raise ValueError("Invalid ROI center or size")
    w, h = image_size
    cw, ch = min(size, w), min(size, h)
    x = int(np.clip(round(center[0] - cw / 2), 0, w - cw))
    y = int(np.clip(round(center[1] - ch / 2), 0, h - ch))
    return (x, y, int(x + cw), int(y + ch))
