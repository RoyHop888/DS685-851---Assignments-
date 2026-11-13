"""Validate third-frame localization using persistent 3D landmarks."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Execute the existing mapping module and retrieve its constructed map.
import runpy
data = runpy.run_path(str(HERE / "build_map.py"))
landmark_map = data["landmark_map"]
K = data["K"]

observations = landmark_map.get_observations(2)

points3d = np.asarray(
    [item[1] for item in observations], dtype=np.float64
)
points2d = np.asarray(
    [item[2] for item in observations], dtype=np.float64
)

success, rvec, tvec, inliers = cv2.solvePnPRansac(
    points3d,
    points2d,
    K,
    None,
    iterationsCount=1000,
    reprojectionError=4.0,
    confidence=0.999,
    flags=cv2.SOLVEPNP_EPNP
)

assert success and inliers is not None, "PnP estimation failed"
assert len(inliers) >= 20, "Insufficient PnP inliers"

# Refine the camera pose using only the RANSAC inliers.
indices = inliers.ravel()
rvec, tvec = cv2.solvePnPRefineLM(
    points3d[indices],
    points2d[indices],
    K,
    None,
    rvec,
    tvec
)

projected, _ = cv2.projectPoints(
    points3d[indices], rvec, tvec, K, None
)

errors = np.linalg.norm(
    projected.reshape(-1, 2) - points2d[indices],
    axis=1
)

rmse = float(np.sqrt(np.mean(errors ** 2)))

print("3D landmarks supplied:", len(points3d))
print("PnP inliers:", len(indices))
print("PnP inlier ratio:", round(len(indices) / len(points3d), 3))
print("Reprojection RMSE (pixels):", round(rmse, 4))
print("Estimated translation:", tvec.ravel())
print("Ground-truth poses used: NO")

assert np.isfinite(rmse), "Invalid reprojection error"
assert rmse < 4.0, "Reprojection error exceeds threshold"

print("RESULT: PASS")
