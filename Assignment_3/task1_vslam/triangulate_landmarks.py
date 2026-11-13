from pathlib import Path
import cv2
import numpy as np
from vslam import detect_and_match

root = Path(__file__).resolve().parent
images = root / "dataset/dataset/sequences/00/image_0"
output = root / "results"
output.mkdir(exist_ok=True)

K = np.array([
    [718.856, 0, 607.1928],
    [0, 718.856, 185.2157],
    [0, 0, 1]
], dtype=np.float64)

image1 = cv2.imread(str(images / "000000.png"), 0)
image2 = cv2.imread(str(images / "000001.png"), 0)

if image1 is None or image2 is None:
    raise RuntimeError("KITTI images not found")

kp1, kp2, matches = detect_and_match(image1, image2)

if len(matches) < 8:
    raise RuntimeError("Insufficient feature matches")

pts1 = np.float64([kp1[m.queryIdx].pt for m in matches])
pts2 = np.float64([kp2[m.trainIdx].pt for m in matches])

E, mask = cv2.findEssentialMat(
    pts1, pts2, K, cv2.RANSAC, 0.999, 1.0
)

if E is None:
    raise RuntimeError("Essential matrix estimation failed")

inliers, R, t, pose_mask = cv2.recoverPose(
    E, pts1, pts2, K, mask=mask
)

valid = pose_mask.ravel() > 0
pts1 = pts1[valid]
pts2 = pts2[valid]

if len(pts1) < 8:
    raise RuntimeError("Insufficient pose inliers")

# Camera 1 is the reference frame.
P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))

# Camera 2 relative to camera 1.
P2 = K @ np.hstack((R, t))

# Triangulate matched image points into homogeneous 3D coordinates.
points4d = cv2.triangulatePoints(
    P1, P2, pts1.T, pts2.T
)

w = points4d[3]
safe = np.abs(w) > 1e-10

points3d = np.full((points4d.shape[1], 3), np.nan)
points3d[safe] = (
    points4d[:3, safe] / w[safe]
).T

# Retain finite landmarks in front of both cameras.
camera2_points = (R @ points3d.T + t).T

valid3d = (
    np.isfinite(points3d).all(axis=1)
    & np.isfinite(camera2_points).all(axis=1)
    & (points3d[:, 2] > 0)
    & (camera2_points[:, 2] > 0)
)

landmarks = points3d[valid3d]

if len(landmarks) == 0:
    raise RuntimeError("No valid 3D landmarks reconstructed")

destination = output / "triangulated_landmarks_frame_000000_000001.csv"

np.savetxt(
    destination,
    landmarks,
    delimiter=",",
    header="x,y,z",
    comments=""
)

print("=== TASK 1: 3D LANDMARK TRIANGULATION ===")
print("ORB feature matches:", len(matches))
print("Recovered pose inliers:", inliers)
print("Valid 3D landmarks:", len(landmarks))
print("Saved:", destination)
print("Coordinate frame: first camera")
print("Scale: arbitrary monocular baseline")
print("RESULT: PASS")
