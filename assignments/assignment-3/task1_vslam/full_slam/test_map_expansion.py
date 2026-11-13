"""Test incremental landmark insertion and observation storage."""

import numpy as np
import cv2

from landmark_map import LandmarkMap
from incremental_triangulation import triangulate_validated

K = np.array([
    [718.856, 0, 607.1928],
    [0, 718.856, 185.2157],
    [0, 0, 1]
], dtype=np.float64)

landmark_map = LandmarkMap()

# Create a simulated existing map.
for i in range(269):
    landmark_map.add_landmark(
        [i * 0.01, 0.0, 8.0],
        frame_id=0,
        pixel=[600.0 + i * 0.1, 180.0]
    )

original_count = len(landmark_map)

# Generate new 3D points.
rng = np.random.default_rng(123)

points = np.column_stack((
    rng.uniform(-2, 2, 100),
    rng.uniform(-1, 1, 100),
    rng.uniform(5, 12, 100)
))

R = np.eye(3)
t2 = np.zeros((3, 1))
t3 = np.array([[-1.0], [0.0], [0.0]])

pixels2, _ = cv2.projectPoints(
    points, np.zeros(3), t2, K, None
)
pixels3, _ = cv2.projectPoints(
    points, np.zeros(3), t3, K, None
)

pixels2 = pixels2.reshape(-1, 2)
pixels3 = pixels3.reshape(-1, 2)

new_points, indices = triangulate_validated(
    K, R, t2, R, t3, pixels2, pixels3
)

new_ids = []

for point, index in zip(new_points, indices):
    landmark_id = landmark_map.add_landmark(
        point,
        frame_id=2,
        pixel=pixels2[index]
    )

    landmark_map.add_observation(
        landmark_id,
        frame_id=3,
        pixel=pixels3[index]
    )

    new_ids.append(landmark_id)

print("Original landmarks:", original_count)
print("New landmarks inserted:", len(new_ids))
print("Total landmarks:", len(landmark_map))
print("Frame-3 observations:", len(landmark_map.get_observations(3)))
print("Unique new IDs:", len(set(new_ids)))

assert original_count == 269
assert len(new_ids) == 100
assert len(landmark_map) == 369
assert len(landmark_map.get_observations(3)) == 100
assert len(set(new_ids)) == 100

print("RESULT: PASS")
