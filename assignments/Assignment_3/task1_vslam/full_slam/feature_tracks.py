"""Persistent ORB feature tracking across KITTI frames."""

from pathlib import Path
import cv2


def track_features(image_folder, frame_count=20):
    folder = Path(image_folder)
    orb = cv2.ORB_create(nfeatures=2000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    previous_des = None
    active = {}
    tracks = {}
    next_id = 0
    continued_counts = []

    for frame in range(frame_count):
        image = cv2.imread(
            str(folder / f"{frame:06d}.png"),
            cv2.IMREAD_GRAYSCALE
        )
        if image is None:
            raise RuntimeError(f"Missing image at frame {frame}")

        keypoints, descriptors = orb.detectAndCompute(image, None)
        if descriptors is None:
            raise RuntimeError(f"No descriptors at frame {frame}")

        current = {}

        if previous_des is not None:
            pairs = matcher.knnMatch(previous_des, descriptors, k=2)
            matches = [
                m for pair in pairs if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]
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

            continued_counts.append(len(current))

        for index, keypoint in enumerate(keypoints):
            if index not in current:
                track_id = next_id
                next_id += 1
                current[index] = track_id
                tracks[track_id] = {frame: keypoint.pt}

        active = current
        previous_des = descriptors

    return tracks, continued_counts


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

    print("Total feature identities:", len(tracks))
    print("Tracks lasting >= 10 frames:", long_tracks)
    print("Tracks lasting all 20 frames:", full_tracks)
    print("Minimum continued tracks:", min(counts))

    assert long_tracks >= 20
    assert min(counts) >= 20
    print("RESULT: PASS")
