import math
import numpy as np

from localization import (
    back_project_pixel,
    optical_to_body,
    camera_to_base,
    base_to_map,
    detection_to_world_frame,
)


def test_transform_chain():
    """
    Hand-computed transform-chain test.


        robot map position:
            x = 1.0 m
            y = 2.0 m
            yaw = 90 degrees
    """

    u = 200.0
    v = 100.0
    depth = 2.0

    robot_x = 1.0
    robot_y = 2.0
    robot_yaw = math.radians(90.0)

    # Run the complete implementation.

    actual = detection_to_world_frame(
        u,
        v,
        depth,
        robot_x,
        robot_y,
        robot_yaw,
    )

    # ---------------------------------------------------------
    # Hand-computed expected result
    # ---------------------------------------------------------
    #
    # Camera intrinsics:
    # fx = fy = 277.13
    # cx = 160
    # cy = 120
    #
    # Optical coordinates:
    #
    # xo = ((200 - 160) * 2) / 277.13
    #    = 0.288673...
    #
    # yo = ((100 - 120) * 2) / 277.13
    #    = -0.144337...
    #
    # zo = 2.0
    #
    # Therefore:
    #
    # p_optical =
    # [ 0.288673,
    #  -0.144337,
    #   2.000000 ]
    #
    # Optical -> ROS body:
    #
    # xb = zo
    # yb = -xo
    # zb = -yo
    #
    # p_camera_body =
    # [ 2.000000,
    #  -0.288673,
    #   0.144337 ]
    #
    # Camera -> base_link translation:
    #
    # [ 0.064,
    #  -0.065,
    #   0.094 ]
    #
    # p_base =
    # [ 2.064000,
    #  -0.353673,
    #   0.238337 ]
    #
    # Robot yaw = +90 degrees.
    #
    # A +90 degree rotation gives:
    #
    # x_rotated = -y_base = 0.353673
    # y_rotated =  x_base = 2.064000
    #
    # Add robot map translation (1, 2):
    #
    # p_map =
    # [ 1.353673,
    #   4.064000,
    #   0.238337 ]
    #

    expected = np.array(
        [
            1.353673,
            4.064000,
            0.238337,
        ]
    )

    tolerance = 1e-5

    print("Actual map coordinate:  ", actual)
    print("Expected map coordinate:", expected)
    print("Difference:             ", actual - expected)

    assert np.allclose(
        actual,
        expected,
        atol=tolerance,
    ), "Transform-chain result does not match hand-computed value."

    print("PASS: transform-chain unit test")


if __name__ == "__main__":
    test_transform_chain()
