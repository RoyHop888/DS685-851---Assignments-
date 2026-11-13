"""Validated two-view triangulation for incremental SLAM."""

import cv2
import numpy as np


def triangulate_validated(
    K, R1, t1, R2, t2, pixels1, pixels2,
    max_error=3.0, min_angle_deg=0.2
):
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    R1 = np.asarray(R1, dtype=np.float64).reshape(3, 3)
    R2 = np.asarray(R2, dtype=np.float64).reshape(3, 3)
    t1 = np.asarray(t1, dtype=np.float64).reshape(3, 1)
    t2 = np.asarray(t2, dtype=np.float64).reshape(3, 1)
    pixels1 = np.asarray(pixels1, dtype=np.float64).reshape(-1, 2)
    pixels2 = np.asarray(pixels2, dtype=np.float64).reshape(-1, 2)

    if len(pixels1) != len(pixels2):
        raise ValueError("Observation counts must match")

    if len(pixels1) == 0:
        return np.empty((0, 3)), np.empty(0, dtype=int)

    P1 = K @ np.hstack((R1, t1))
    P2 = K @ np.hstack((R2, t2))

    homogeneous = cv2.triangulatePoints(
        P1, P2, pixels1.T, pixels2.T
    )

    w = homogeneous[3]
    valid_w = np.abs(w) > 1e-10

    points = np.full((len(w), 3), np.nan)
    points[valid_w] = (
        homogeneous[:3, valid_w] / w[valid_w]
    ).T

    finite = np.isfinite(points).all(axis=1)
    safe = np.where(finite[:, None], points, 0.0)

    camera1 = (R1 @ safe.T + t1).T
    camera2 = (R2 @ safe.T + t2).T

    C1 = (-R1.T @ t1).ravel()
    C2 = (-R2.T @ t2).ravel()

    rays1 = safe - C1
    rays2 = safe - C2

    norms = (
        np.linalg.norm(rays1, axis=1) *
        np.linalg.norm(rays2, axis=1)
    )

    cosines = np.ones(len(safe))
    valid_norms = norms > 1e-12

    cosines[valid_norms] = (
        np.sum(
            rays1[valid_norms] * rays2[valid_norms],
            axis=1
        ) / norms[valid_norms]
    )

    angles = np.degrees(
        np.arccos(np.clip(cosines, -1.0, 1.0))
    )

    projected1, _ = cv2.projectPoints(
        safe, cv2.Rodrigues(R1)[0], t1, K, None
    )
    projected2, _ = cv2.projectPoints(
        safe, cv2.Rodrigues(R2)[0], t2, K, None
    )

    error1 = np.linalg.norm(
        projected1.reshape(-1, 2) - pixels1,
        axis=1
    )
    error2 = np.linalg.norm(
        projected2.reshape(-1, 2) - pixels2,
        axis=1
    )

    valid = (
        finite
        & (camera1[:, 2] > 0)
        & (camera2[:, 2] > 0)
        & (angles >= min_angle_deg)
        & (error1 <= max_error)
        & (error2 <= max_error)
    )

    indices = np.flatnonzero(valid)
    return points[indices], indices


if __name__ == "__main__":
    K = np.array([
        [718.856, 0, 607.1928],
        [0, 718.856, 185.2157],
        [0, 0, 1]
    ], dtype=np.float64)

    rng = np.random.default_rng(42)

    points = np.column_stack((
        rng.uniform(-2, 2, 100),
        rng.uniform(-1, 1, 100),
        rng.uniform(5, 15, 100)
    ))

    R = np.eye(3)
    t1 = np.zeros((3, 1))
    t2 = np.array([[-1.0], [0.0], [0.0]])

    pixels1, _ = cv2.projectPoints(
        points, np.zeros(3), t1, K, None
    )
    pixels2, _ = cv2.projectPoints(
        points, np.zeros(3), t2, K, None
    )

    reconstructed, indices = triangulate_validated(
        K, R, t1, R, t2,
        pixels1.reshape(-1, 2),
        pixels2.reshape(-1, 2)
    )

    errors = np.linalg.norm(
        reconstructed - points[indices],
        axis=1
    )

    print("Synthetic 3D points:", len(points))
    print("Accepted landmarks:", len(reconstructed))
    print("Maximum reconstruction error:", float(errors.max()))

    assert len(reconstructed) == 100
    assert errors.max() < 1e-5

    print("RESULT: PASS")
