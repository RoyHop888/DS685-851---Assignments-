"""Persistent feature tracking with essential-matrix RANSAC filtering."""

from pathlib import Path
import cv2
import numpy as np

K = np.array([
    [718.856, 0, 607.1928],
    [0, 718.856, 185.2157],
    [0, 0, 1]
], dtype=np.float64)


def track_features(image_folder, frame_count=20):
    folder = Path(image_folder)
    orb = cv2.ORB_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    previous_keypoints = None
    previous_descriptors = None
    active = {}
    tracks = {}
    next_id = 0
    verified_counts = []

    for frame in range(frame_count):
        image = cv2.imread(
            str(folder / f"{frame:06d}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if image is None:
            raise RuntimeError(f"Missing frame {frame}")

        keypoints, descriptors = orb.detectAndCompute(image, None)
        if descriptors is None:
            raise RuntimeError(f"No descriptors in frame {frame}")

        current = {}

        if previous_descriptors is not None:
            pairs = matcher.knnMatch(
                previous_descriptors, descriptors, k=2
            )

            matches = [
                m for pair in pairs if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]

            if len(matches) >= 8:
                points1 = np.float64([
                    previous_keypoints[m.queryIdx].pt
                    for m in matches
                ])
                points2 = np.float64([
                    keypoints[m.trainIdx].pt
                    for m in matches
                ])

                E, mask = cv2.findEssentialMat(
                    points1, points2, K,
                    cv2.RANSAC, 0.999, 1.0
                )

                if E is not None and mask is not None:
                    matches = [
                        m for m, valid in zip(matches, mask.ravel())
                        if valid
                    ]
                else:
                    matches = []
            else:
                matches = []

            matches.sort(key=lambda m: m.distance)
            used = set()

            for match in matches:
                if match.trainIdx in used:
                    continue
                used.add(match.trainIdx)

                if match.queryIdx in active:
                    track_id = active[match.queryIdx]
                    current[match.trainIdx] = track_id
                    tracks[track_id][frame] = (
                        keypoints[match.trainIdx].pt
                    )

            verified_counts.append(len(current))

        for index, keypoint in enumerate(keypoints):
            if index not in current:
                track_id = next_id
                next_id += 1
                current[index] = track_id
                tracks[track_id] = {frame: keypoint.pt}

        active = current
        previous_keypoints = keypoints
        previous_descriptors = descriptors

    return tracks, verified_counts


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    images = root / "dataset/dataset/sequences/00/image_0"

    tracks, counts = track_features(images, frame_count=20)

    long_tracks = sum(
        len(observations) >= 10
        for observations in tracks.values()
    )

    full_tracks = sum(
        len(observations) == 20
        for observations in tracks.values()
    )

    print("Frames processed:", 20)
    print("Total feature identities:", len(tracks))
    print("Tracks lasting >= 10 frames:", long_tracks)
    print("Tracks lasting all 20 frames:", full_tracks)
    print("Minimum geometrically verified tracks per pair:", min(counts))
    print("Average verified tracks per pair:", round(np.mean(counts), 1))

    assert len(counts) == 19
    assert min(counts) >= 20
    assert long_tracks >= 10

    print("RESULT: PASS")
