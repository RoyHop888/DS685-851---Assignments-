"""Incremental monocular mapping using estimated camera poses."""

import cv2
import numpy as np

from incremental_triangulation import triangulate_validated


def advance_map(landmark_map, K, previous_frame, next_frame,
                previous_keypoints, previous_descriptors,
                next_keypoints, next_descriptors):
    """Localize next_frame and extend the landmark map."""

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(
        previous_descriptors, next_descriptors, k=2
    )

    matches = sorted(
        [m for pair in pairs if len(pair) == 2
         for m, n in [pair] if m.distance < 0.75 * n.distance],
        key=lambda m: m.distance
    )

    observations = landmark_map.get_observations(previous_frame)
    assert len(observations) >= 20

    map_pixels = np.float32([o[2] for o in observations])
    map_points = np.float64([o[1] for o in observations])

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

    R_previous, t_previous, _, _ = estimate_pose(
        map_points, map_pixels
    )

    # Associate previous-frame features with mapped landmarks.
    index = cv2.flann_Index(
        map_pixels, dict(algorithm=1, trees=4)
    )

    previous_pixels = np.float32(
        [kp.pt for kp in previous_keypoints]
    )

    nearest, distances = index.knnSearch(
        previous_pixels, 1, params={}
    )

    existing = {
        i: int(nearest[i, 0])
        for i in range(len(previous_pixels))
        if distances[i, 0] <= 0.25
    }

    correspondences = []
    used_map = set()
    used_target = set()

    for match in matches:
        j = existing.get(match.queryIdx)

        if j is None or j in used_map:
            continue

        if match.trainIdx in used_target:
            continue

        used_map.add(j)
        used_target.add(match.trainIdx)

        correspondences.append((
            observations[j][0],
            map_points[j],
            next_keypoints[match.trainIdx].pt
        ))

    assert len(correspondences) >= 20

    object_points = np.float64(
        [c[1] for c in correspondences]
    )
    image_points = np.float64(
        [c[2] for c in correspondences]
    )

    R_next, t_next, rv_next, inliers = estimate_pose(
        object_points, image_points
    )

    projected, _ = cv2.projectPoints(
        object_points[inliers],
        rv_next, t_next, K, None
    )

    errors = np.linalg.norm(
        projected.reshape(-1, 2) - image_points[inliers],
        axis=1
    )

    accepted_existing = inliers[errors <= 4.0]

    for i in accepted_existing:
        landmark_id, _, pixel = correspondences[int(i)]
        landmark_map.add_observation(
            landmark_id, next_frame, pixel
        )

    # Find unmapped feature correspondences.
    new_matches = []
    used_new_targets = set(used_target)

    for match in matches:
        if match.queryIdx in existing:
            continue

        if match.trainIdx in used_new_targets:
            continue

        used_new_targets.add(match.trainIdx)
        new_matches.append(match)

    new_count = 0

    if len(new_matches) >= 8:
        p_previous = np.float64([
            previous_keypoints[m.queryIdx].pt
            for m in new_matches
        ])
        p_next = np.float64([
            next_keypoints[m.trainIdx].pt
            for m in new_matches
        ])

        E, mask = cv2.findEssentialMat(
            p_previous, p_next, K,
            cv2.RANSAC, 0.999, 1.0
        )

        if E is not None and mask is not None:
            keep = mask.ravel().astype(bool)
            p_previous = p_previous[keep]
            p_next = p_next[keep]

            if len(p_previous) >= 8:
                points3d, accepted = triangulate_validated(
                    K,
                    R_previous, t_previous,
                    R_next, t_next,
                    p_previous, p_next,
                    max_error=3.0,
                    min_angle_deg=0.2
                )

                for point, i in zip(points3d, accepted):
                    landmark_id = landmark_map.add_landmark(
                        point,
                        previous_frame,
                        p_previous[i]
                    )
                    landmark_map.add_observation(
                        landmark_id,
                        next_frame,
                        p_next[i]
                    )
                    new_count += 1

    camera_center = (-R_next.T @ t_next).ravel()

    return {
        "frame": next_frame,
        "matches": len(matches),
        "correspondences": len(correspondences),
        "pnp_inliers": len(inliers),
        "tracked_existing": len(accepted_existing),
        "new_landmarks": new_count,
        "total_landmarks": len(landmark_map),
        "camera_center": camera_center
    }
