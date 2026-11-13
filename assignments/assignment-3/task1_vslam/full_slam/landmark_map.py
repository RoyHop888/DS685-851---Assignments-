"""Persistent 3D landmark storage for the visual SLAM pipeline."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Landmark:
    landmark_id: int
    position: np.ndarray
    observations: dict = field(default_factory=dict)


class LandmarkMap:
    def __init__(self):
        self.landmarks = {}
        self.next_id = 0

    def add_landmark(self, position, frame_id, pixel):
        position = np.asarray(position, dtype=np.float64).reshape(3)
        pixel = np.asarray(pixel, dtype=np.float64).reshape(2)

        if not np.isfinite(position).all() or not np.isfinite(pixel).all():
            raise ValueError("Landmark position and pixel must be finite")

        landmark_id = self.next_id
        self.next_id += 1

        self.landmarks[landmark_id] = Landmark(
            landmark_id,
            position.copy(),
            {int(frame_id): pixel.copy()}
        )
        return landmark_id

    def add_observation(self, landmark_id, frame_id, pixel):
        landmark = self.landmarks[landmark_id]
        pixel = np.asarray(pixel, dtype=np.float64).reshape(2)

        if not np.isfinite(pixel).all():
            raise ValueError("Observation must be finite")

        landmark.observations[int(frame_id)] = pixel.copy()

    def get_landmark(self, landmark_id):
        return self.landmarks[landmark_id]

    def get_observations(self, frame_id):
        return [
            (landmark.landmark_id, landmark.position.copy(),
             landmark.observations[frame_id].copy())
            for landmark in self.landmarks.values()
            if frame_id in landmark.observations
        ]

    def __len__(self):
        return len(self.landmarks)


if __name__ == "__main__":
    landmark_map = LandmarkMap()
    landmark_id = landmark_map.add_landmark(
        [1.0, 2.0, 5.0], 0, [320.0, 240.0]
    )
    landmark_map.add_observation(landmark_id, 1, [322.0, 241.0])

    assert len(landmark_map) == 1
    assert len(landmark_map.get_observations(0)) == 1
    assert len(landmark_map.get_observations(1)) == 1
    assert len(landmark_map.get_landmark(landmark_id).observations) == 2

    print("Persistent landmark storage: PASS")
    print("Multi-frame observation tracking: PASS")
    print("RESULT: PASS")
