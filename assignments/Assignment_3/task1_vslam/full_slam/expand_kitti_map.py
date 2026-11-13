"""Expand the initial KITTI landmark map using frames 2 and 3."""

from pathlib import Path
import runpy
import cv2
import numpy as np

from incremental_triangulation import triangulate_validated

HERE = Path(__file__).resolve().parent
data = runpy.run_path(str(HERE / "build_map.py"))

landmark_map = data["landmark_map"]
K = data["K"]

folder = HERE.parent / "dataset/dataset/sequences/00/image_0"

orb = cv2.ORB_create(nfeatures=2000)
keypoints = {}
descriptors = {}

for frame in (2, 3):
    image = cv2.imread(str(folder / f"{frame:06d}.png"), 0)
    assert image is not None
    keypoints[frame], descriptors[frame] = orb.detectAndCompute(
        image, None
    )

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = matcher.knnMatch(descriptors[2], descriptors[3], k=2)

matches = sorted(
    [
        m for pair in pairs if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ],
    key=lambda m: m.distance
)

observations = landmark_map.get_observations(2)
map_pixels = np.float32([o[2] for o in observations])
map_points = np.float64([o[1] for o in observations])

# Localize frame 2.
success, rv2, tv2, inliers2 = cv2.solvePnPRansac(
    map_points, map_pixels, K, None,
    iterationsCount=1000,
    reprojectionError=4.0,
    confidence=0.999,
    flags=cv2.SOLVEPNP_EPNP
)
assert success and inliers2 is not None

idx2 = inliers2.ravel()
rv2, tv2 = cv2.solvePnPRefineLM(
    map_points[idx2], map_pixels[idx2],
    K, None, rv2, tv2
)
R2, _ = cv2.Rodrigues(rv2)

# Associate frame-2 keypoints with existing landmarks.
index = cv2.flann_Index(
    map_pixels, dict(algorithm=1, trees=4)
)
kp_pixels = np.float32([k.pt for k in keypoints[2]])
nearest, distances = index.knnSearch(
    kp_pixels, 1, params={}
)

existing = {
    i: int(nearest[i, 0])
    for i in range(len(kp_pixels))
    if distances[i, 0] <= 0.25
}

# Localize frame 3 using existing landmarks.
correspondences = []
used_landmarks = set()
used_targets = set()

for match in matches:
    landmark_index = existing.get(match.queryIdx)

    if landmark_index is None:
        continue

    if landmark_index in used_landmarks:
        continue

    if match.trainIdx in used_targets:
        continue

    used_landmarks.add(landmark_index)
    used_targets.add(match.trainIdx)

    correspondences.append((
        map_points[landmark_index],
        keypoints[3][match.trainIdx].pt
    ))

assert len(correspondences) >= 20

object_points = np.float64([c[0] for c in correspondences])
image_points = np.float64([c[1] for c in correspondences])

success, rv3, tv3, inliers3 = cv2.solvePnPRansac(
    object_points, image_points, K, None,
    iterationsCount=1000,
    reprojectionError=4.0,
    confidence=0.999,
    flags=cv2.SOLVEPNP_EPNP
)
assert success and inliers3 is not None

idx3 = inliers3.ravel()
rv3, tv3 = cv2.solvePnPRefineLM(
    object_points[idx3], image_points[idx3],
    K, None, rv3, tv3
)
R3, _ = cv2.Rodrigues(rv3)

# Identify feature matches not associated with existing landmarks.
new_matches = []
used_new_targets = set()

for match in matches:
    if match.queryIdx in existing:
        continue
    if match.trainIdx in used_new_targets:
        continue

    used_new_targets.add(match.trainIdx)
    new_matches.append(match)

points2 = np.float64([
    keypoints[2][m.queryIdx].pt for m in new_matches
])
points3 = np.float64([
    keypoints[3][m.trainIdx].pt for m in new_matches
])

E, mask = cv2.findEssentialMat(
    points2, points3, K,
    cv2.RANSAC, 0.999, 1.0
)
assert E is not None and mask is not None

keep = mask.ravel().astype(bool)
points2 = points2[keep]
points3 = points3[keep]

new_points, accepted = triangulate_validated(
    K, R2, tv2, R3, tv3,
    points2, points3,
    max_error=3.0,
    min_angle_deg=0.2
)

original_count = len(landmark_map)
new_ids = []

for point, match_index in zip(new_points, accepted):
    landmark_id = landmark_map.add_landmark(
        point,
        frame_id=2,
        pixel=points2[match_index]
    )

    landmark_map.add_observation(
        landmark_id,
        frame_id=3,
        pixel=points3[match_index]
    )

    new_ids.append(landmark_id)

print("Original KITTI landmarks:", original_count)
print("New KITTI landmarks inserted:", len(new_ids))
print("Total landmarks:", len(landmark_map))
print("Frame-3 observations:", len(landmark_map.get_observations(3)))
print("Unique new landmark IDs:", len(set(new_ids)))
print("Ground-truth poses used: NO")

assert original_count == 269
assert len(new_ids) >= 20
assert len(landmark_map) == original_count + len(new_ids)
assert len(set(new_ids)) == len(new_ids)
assert len(landmark_map.get_observations(3)) == len(new_ids)
assert np.isfinite(new_points).all()

print("RESULT: PASS")
