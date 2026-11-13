"""Prepare geometrically verified multi-frame feature observations."""

from pathlib import Path
import numpy as np

from feature_tracks_geometric import track_features


def prepare_observations(image_folder, frame_count=20):
    tracks, verified_counts = track_features(
        image_folder, frame_count=frame_count
    )

    observations = {}

    for track_id, frames in tracks.items():
        if len(frames) < 2:
            continue

        ordered = sorted(frames.items())

        observations[track_id] = {
            int(frame): np.asarray(pixel, dtype=np.float64)
            for frame, pixel in ordered
        }

    return observations, verified_counts


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    images = root / "dataset/dataset/sequences/00/image_0"

    observations, counts = prepare_observations(
        images, frame_count=20
    )

    lengths = [
        len(frames) for frames in observations.values()
    ]

    long_tracks = sum(length >= 10 for length in lengths)
    total_observations = sum(lengths)

    print("Frames processed:", 20)
    print("Tracks with >= 2 observations:", len(observations))
    print("Total stored observations:", total_observations)
    print("Tracks lasting >= 10 frames:", long_tracks)
    print("Maximum track length:", max(lengths))
    print("Minimum verified frame-pair tracks:", min(counts))

    assert len(observations) >= 100
    assert total_observations > len(observations)
    assert long_tracks >= 10
    assert all(
        np.isfinite(pixel).all()
        for frames in observations.values()
        for pixel in frames.values()
    )

    print("RESULT: PASS")
