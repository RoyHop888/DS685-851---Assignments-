"""Extend the KITTI map through frame 4 without ground-truth poses."""

import runpy
from pathlib import Path
import cv2
import numpy as np

from incremental_triangulation import triangulate_validated

HERE = Path(__file__).resolve().parent
data = runpy.run_path(str(HERE / "expand_kitti_map.py"))
landmark_map, K = data["landmark_map"], data["K"]

folder = HERE.parent / "dataset/dataset/sequences/00/image_0"
orb = cv2.ORB_create(nfeatures=2000)

kp, desc = {}, {}
for frame in (3, 4):
    image = cv2.imread(str(folder / f"{frame:06d}.png"), 0)
    assert image is not None
    kp[frame], desc[frame] = orb.detectAndCompute(image, None)
    assert desc[frame] is not None

pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
    desc[3], desc[4], k=2
)
matches = sorted(
    [m for pair in pairs if len(pair) == 2
     for m, n in [pair] if m.distance < 0.75 * n.distance],
    key=lambda m: m.distance
)

obs3 = landmark_map.get_observations(3)
map_pixels = np.float32([o[2] for o in obs3])
map_points = np.float64([o[1] for o in obs3])

def estimate_pose(points3d, pixels2d):
    ok, rv, tv, inliers = cv2.solvePnPRansac(
        points3d, pixels2d, K, None,
        iterationsCount=1000,
        reprojectionError=4.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP
    )
    assert ok and inliers is not None and len(inliers) >= 20
    idx = inliers.ravel()
    rv, tv = cv2.solvePnPRefineLM(
        points3d[idx], pixels2d[idx], K, None, rv, tv
    )
    R, _ = cv2.Rodrigues(rv)
    return R, tv, rv, idx

R3, t3, rv3, in3 = estimate_pose(map_points, map_pixels)

index = cv2.flann_Index(map_pixels, dict(algorithm=1, trees=4))
kp_pixels = np.float32([k.pt for k in kp[3]])
nearest, distances = index.knnSearch(kp_pixels, 1, params={})

existing = {
    i: int(nearest[i, 0])
    for i in range(len(kp_pixels))
    if distances[i, 0] <= 0.25
}

correspondences = []
used_map, used_target = set(), set()

for m in matches:
    j = existing.get(m.queryIdx)
    if j is None or j in used_map or m.trainIdx in used_target:
        continue
    used_map.add(j)
    used_target.add(m.trainIdx)
    correspondences.append((
        obs3[j][0],
        map_points[j],
        kp[4][m.trainIdx].pt
    ))

assert len(correspondences) >= 20
obj = np.float64([c[1] for c in correspondences])
img = np.float64([c[2] for c in correspondences])

R4, t4, rv4, in4 = estimate_pose(obj, img)

projected, _ = cv2.projectPoints(obj[in4], rv4, t4, K, None)
errors = np.linalg.norm(
    projected.reshape(-1, 2) - img[in4], axis=1
)
accepted_existing = in4[errors <= 4.0]

original_count = len(landmark_map)

for i in accepted_existing:
    landmark_id, _, pixel = correspondences[int(i)]
    landmark_map.add_observation(landmark_id, 4, pixel)

# Reserve frame-4 features already used by mapped correspondences.
new_matches = []
used_new_targets = set(used_target)

for m in matches:
    if m.queryIdx in existing or m.trainIdx in used_new_targets:
        continue
    used_new_targets.add(m.trainIdx)
    new_matches.append(m)

assert len(new_matches) >= 20

p3 = np.float64([kp[3][m.queryIdx].pt for m in new_matches])
p4 = np.float64([kp[4][m.trainIdx].pt for m in new_matches])

E, mask = cv2.findEssentialMat(
    p3, p4, K, cv2.RANSAC, 0.999, 1.0
)
assert E is not None and mask is not None

keep = mask.ravel().astype(bool)
p3, p4 = p3[keep], p4[keep]

new_points, accepted = triangulate_validated(
    K, R3, t3, R4, t4, p3, p4,
    max_error=3.0,
    min_angle_deg=0.2
)

new_ids = []
for point, i in zip(new_points, accepted):
    landmark_id = landmark_map.add_landmark(
        point, frame_id=3, pixel=p3[i]
    )
    landmark_map.add_observation(
        landmark_id, frame_id=4, pixel=p4[i]
    )
    new_ids.append(landmark_id)

frame4_obs = landmark_map.get_observations(4)
frame4_ids = [o[0] for o in frame4_obs]

print("Original KITTI landmarks:", original_count)
print("Existing landmarks tracked into frame 4:", len(accepted_existing))
print("New landmarks inserted:", len(new_ids))
print("Total landmarks:", len(landmark_map))
print("Frame-4 observations:", len(frame4_obs))
print("Unique frame-4 landmark IDs:", len(set(frame4_ids)))
print("Ground-truth poses used: NO")

assert original_count == 632
assert len(accepted_existing) >= 100
assert len(new_ids) >= 20
assert len(landmark_map) == original_count + len(new_ids)
assert len(frame4_obs) == len(accepted_existing) + len(new_ids)
assert len(set(frame4_ids)) == len(frame4_obs)
assert np.isfinite(new_points).all()

print("RESULT: PASS")
