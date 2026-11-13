"""Build a persistent three-frame landmark map from KITTI images."""
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from landmark_map import LandmarkMap

IMAGES = HERE.parent / "dataset/dataset/sequences/00/image_0"
K = np.array([
    [718.856, 0, 607.1928],
    [0, 718.856, 185.2157],
    [0, 0, 1]
], dtype=np.float64)

images = [
    cv2.imread(str(IMAGES / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
    for i in range(3)
]
assert all(im is not None for im in images), "Missing KITTI image"

orb = cv2.ORB_create(nfeatures=2000)
features = [orb.detectAndCompute(im, None) for im in images]
assert all(desc is not None for _, desc in features)

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

def match(a, b):
    pairs = matcher.knnMatch(a, b, k=2)
    return [
        m for pair in pairs if len(pair) == 2
        for m, n in [pair] if m.distance < 0.75 * n.distance
    ]

m01 = match(features[0][1], features[1][1])
m12 = match(features[1][1], features[2][1])
next_index = {m.queryIdx: m.trainIdx for m in m12}

tracks = [
    (m.queryIdx, m.trainIdx, next_index[m.trainIdx])
    for m in m01 if m.trainIdx in next_index
]
assert len(tracks) >= 20, "Insufficient tracks"

keypoints = [item[0] for item in features]
pts0 = np.float64([keypoints[0][a].pt for a, b, c in tracks])
pts1 = np.float64([keypoints[1][b].pt for a, b, c in tracks])

E, mask = cv2.findEssentialMat(
    pts0, pts1, K, cv2.RANSAC, 0.999, 1.0
)
assert E is not None, "Essential matrix failed"

inliers, R, t, pose_mask = cv2.recoverPose(
    E, pts0, pts1, K, mask=mask
)

P0 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
P1 = K @ np.hstack((R, t))

valid = pose_mask.ravel() > 0
selected = np.flatnonzero(valid)

points4d = cv2.triangulatePoints(
    P0, P1, pts0[valid].T, pts1[valid].T
)

landmark_map = LandmarkMap()

for j, index in enumerate(selected):
    homogeneous = points4d[:, j]
    if abs(homogeneous[3]) < 1e-10:
        continue

    xyz = homogeneous[:3] / homogeneous[3]
    xyz1 = R @ xyz + t.ravel()

    if not np.isfinite(xyz).all():
        continue
    if xyz[2] <= 0 or xyz1[2] <= 0:
        continue

    a, b, c = tracks[index]
    landmark_id = landmark_map.add_landmark(
        xyz, 0, keypoints[0][a].pt
    )
    landmark_map.add_observation(
        landmark_id, 1, keypoints[1][b].pt
    )
    landmark_map.add_observation(
        landmark_id, 2, keypoints[2][c].pt
    )

count = len(landmark_map)
assert count >= 20, "Insufficient valid landmarks"

for landmark in landmark_map.landmarks.values():
    assert set(landmark.observations) == {0, 1, 2}

print("Three-frame feature tracks:", len(tracks))
print("Valid persistent 3D landmarks:", count)
print("Observations per landmark: 3")
print("Coordinate frame: first camera")
print("Scale: arbitrary monocular baseline")
print("RESULT: PASS")
