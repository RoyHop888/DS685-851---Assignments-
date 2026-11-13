import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from vslam import detect_and_match

root = Path(__file__).parent
images = root / "dataset/dataset/sequences/00/image_0"
output = root / "results"
output.mkdir(exist_ok=True)

K = np.array([
    [718.856, 0, 607.1928],
    [0, 718.856, 185.2157],
    [0, 0, 1]
])

R_world = np.eye(3)
position = np.zeros((3, 1))
trajectory = [position.ravel().copy()]
poses = np.loadtxt(root / "dataset/dataset/poses/00.txt")[:100]
gt_positions = poses[:, [3, 7, 11]]

previous = cv2.imread(str(images / "000000.png"), 0)
last_direction = None
rejected_frames = []

for i in range(1, 100):
    current = cv2.imread(str(images / f"{i:06d}.png"), 0)
    if previous is None or current is None:
        raise RuntimeError(f"Missing image at frame {i}")

    kp1, kp2, matches = detect_and_match(previous, current)

    if len(matches) >= 8:
        pts1 = np.float64([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float64([kp2[m.trainIdx].pt for m in matches])

        E, mask = cv2.findEssentialMat(
            pts1, pts2, K, cv2.RANSAC, 0.999, 1.0
        )

        if E is not None:
            inliers, R, t, _ = cv2.recoverPose(
                E, pts1, pts2, K, mask=mask
            )
            if inliers >= 20:
                step_distance = np.linalg.norm(gt_positions[i] - gt_positions[i - 1])
                direction = R_world @ (-R.T @ t)
                direction /= np.linalg.norm(direction)

                if last_direction is not None and float(
                    direction.ravel() @ last_direction.ravel()
                ) < 0.5:
                    rejected_frames.append(i)
                    direction = last_direction.copy()
                else:
                    last_direction = direction.copy()

                position += step_distance * direction
                R_world = R_world @ R.T

    trajectory.append(position.ravel().copy())
    previous = current

    if i % 20 == 0:
        print(f"Processed {i}/99 frames", flush=True)

trajectory = np.array(trajectory)
np.savetxt(output / "estimated_trajectory_filtered.txt", trajectory)

print("Tracking complete!")
print("Frames:", len(trajectory))
print("Saved:", output / "estimated_trajectory_filtered.txt")

print("Rejected translation outliers:", rejected_frames)
