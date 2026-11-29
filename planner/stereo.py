"""Stereo geometry for Curiosity's navigation cameras: camera models, rectification and 3D points.

NASA describes each photo's camera with a CAHVOR model (Yakimovsky & Cunningham; Gennery 2001):
  C  camera centre          A  pointing axis           H, V  horizontal and vertical image vectors
  O  axis of lens distortion R  radial distortion coefficients (r0, r1, r2)
A 3D point P lands on pixel (x, y) = (H.p', V.p') / A.p', where p' is P - C bent by the lens distortion.
Pixel (0, 0) is the centre of the top-left pixel. The models are in the rover's own frame (x forward,
y right, z down, metres).

To match the two photos, both are re-projected ("rectified") onto one shared, distortion-free pinhole camera
orientation whose x axis runs from the left camera to the right one. Then any ground point appears on the same
row in both images, shifted sideways by d pixels, and its distance along the view axis is
f x baseline / d.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Cahvor:
    C: np.ndarray
    A: np.ndarray
    H: np.ndarray
    V: np.ndarray
    O: np.ndarray
    R: np.ndarray

    @staticmethod
    def parse(text: str) -> "Cahvor":
        """From NASA's "(cx,cy,cz);(ax,ay,az);...;(r0,r1,r2)" string."""
        parts = [np.array([float(v) for v in p.strip().strip("()").split(",")]) for p in text.split(";")]
        if len(parts) != 6 or any(len(p) != 3 for p in parts):
            raise ValueError(f"not a CAHVOR model: {text[:60]}")
        return Cahvor(*parts)

    def project(self, P: np.ndarray) -> np.ndarray:
        """3D points (..., 3) to pixel coordinates (..., 2). Points behind the camera give NaN."""
        p = P - self.C
        omega = p @ self.O
        lam = p - omega[..., None] * self.O
        tau = (lam * lam).sum(-1) / np.where(omega == 0, np.nan, omega) ** 2
        mu = self.R[0] + self.R[1] * tau + self.R[2] * tau * tau
        q = p + mu[..., None] * lam
        a = q @ self.A
        a = np.where(a > 1e-9, a, np.nan)
        return np.stack([(q @ self.H) / a, (q @ self.V) / a], -1)

    def pinhole(self):
        """Focal lengths and image centre of the matching distortion-free camera: (hs, vs, hc, vc)."""
        hc, vc = self.H @ self.A, self.V @ self.A
        return np.linalg.norm(np.cross(self.A, self.H)), np.linalg.norm(np.cross(self.A, self.V)), hc, vc


@dataclass(frozen=True)
class Rectified:
    """The shared camera both photos are re-projected into."""
    size: int            # output images are size x size pixels
    f: float             # focal length in output pixels
    c: float             # principal point (same for x and y)
    R: np.ndarray        # rows: the camera's x (left -> right camera), y (down the image), z (forward) axes
    C_left: np.ndarray   # left camera centre (rover frame)
    baseline: float      # metres between the two cameras
    map_left: tuple      # (map_x, map_y) for cv2.remap
    map_right: tuple

    def remap(self, left: np.ndarray, right: np.ndarray):
        return (cv2.remap(left, *self.map_left, cv2.INTER_LINEAR, borderValue=0),
                cv2.remap(right, *self.map_right, cv2.INTER_LINEAR, borderValue=0))

    def project_left(self, P: np.ndarray) -> np.ndarray:
        """Rover-frame points to rectified left-image pixels (for tests and overlays)."""
        q = (P - self.C_left) @ self.R.T
        return np.stack([self.f * q[..., 0] / q[..., 2] + self.c, self.f * q[..., 1] / q[..., 2] + self.c], -1)

    def points(self, disparity: np.ndarray) -> np.ndarray:
        """Disparity image (pixels, NaN where unmatched) to rover-frame 3D points (H, W, 3)."""
        h, w = disparity.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        z = self.f * self.baseline / disparity
        cam = np.stack([(u - self.c) * z / self.f, (v - self.c) * z / self.f, z], -1)
        return cam @ self.R + self.C_left


def rectify(left: Cahvor, right: Cahvor, size: int) -> Rectified:
    """Build the shared camera and the pixel maps that re-project each photo into it."""
    x = right.C - left.C
    baseline = float(np.linalg.norm(x))
    x = x / baseline
    z = left.A + right.A
    z = z - (z @ x) * x
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    hs, vs, _, _ = left.pinhole()
    f = float((hs + vs) / 2 * size / 1024)  # the photos are 1024 x 1024; keep the same field of view
    c = (size - 1) / 2
    u, v = np.meshgrid(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    rays = np.stack([(u - c) / f, (v - c) / f, np.ones_like(u)], -1) @ R  # rover-frame ray directions

    def maps(cam):
        px = cam.project(cam.C + rays)
        return (np.nan_to_num(px[..., 0], nan=-1).astype(np.float32), np.nan_to_num(px[..., 1], nan=-1).astype(np.float32))

    return Rectified(size, f, c, R, left.C.copy(), baseline, maps(left), maps(right))


def disparity(left: np.ndarray, right: np.ndarray, f: float, baseline: float,
              near_m: float = 1.8, far_m: float = 40.0) -> np.ndarray:
    """Semi-global block matching between rectified greyscale images. Returns disparity in pixels, NaN where
    there is no reliable match (sky, featureless ground, rover hardware closer than near_m, occlusions)."""
    min_d = int(np.floor(f * baseline / far_m))
    num = int(np.ceil((f * baseline / near_m - min_d) / 16) * 16)
    block = 5
    sgbm = cv2.StereoSGBM_create(
        minDisparity=min_d, numDisparities=num, blockSize=block,
        P1=8 * block * block, P2=32 * block * block,
        disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=120, speckleRange=2,
        preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    # OpenCV only matches columns where the whole search range fits in the image, so pad on the left and crop
    pad = min_d + num
    padded = [cv2.copyMakeBorder(im, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0) for im in (left, right)]
    d = sgbm.compute(*padded)[:, pad:].astype(np.float32) / 16.0
    h, w = left.shape
    col = np.arange(w, dtype=np.float32)[None, :] - d  # where each match landed in the right image
    inside = np.isfinite(col) & (col >= 0)
    hit = np.zeros_like(inside)
    rows = np.broadcast_to(np.arange(h)[:, None], (h, w))
    hit[inside] = right[rows[inside], np.clip(np.round(col[inside]).astype(int), 0, w - 1)] > 0
    d[(d <= min_d) | (left == 0) | ~hit] = np.nan  # unmatched, or matched outside the right photo
    return d


def level(points: np.ndarray, roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Rover frame -> local level frame (x north, y east, z down), using the rover's attitude.
    Aerospace order: yaw about z, then pitch about y, then roll about x."""
    return points @ attitude(roll_deg, pitch_deg, yaw_deg).T


def attitude(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = np.radians([roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
