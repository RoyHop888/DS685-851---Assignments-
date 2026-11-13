import cv2
import numpy as np


def detect_and_match(image1, image2):
    """Detect ORB features and match them across two images."""
    orb = cv2.ORB_create(nfeatures=2000)

    kp1, des1 = orb.detectAndCompute(image1, None)
    kp2, des2 = orb.detectAndCompute(image2, None)

    if des1 is None or des2 is None:
        return kp1, kp2, []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)

    good_matches = [
        m for pair in pairs
        if len(pair) == 2
        for m, n in [pair]
        if m.distance < 0.75 * n.distance
    ]

    return kp1, kp2, good_matches


if __name__ == "__main__":
    print("Task 1: Visual SLAM")
    print("ORB feature detection and matching: READY")
