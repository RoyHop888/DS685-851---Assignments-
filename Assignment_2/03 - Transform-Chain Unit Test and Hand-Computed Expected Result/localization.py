import math
import numpy as np


# Intel RealSense D435i camera intrinsics from the assignment
FX = 277.13
FY = 277.13
CX = 160.0
CY = 120.0

# Camera position relative to base_link, in meters
CAMERA_TRANSLATION = np.array([0.064, -0.065, 0.094], dtype=float)


def median_depth_from_bbox(
    depth_image,
    bbox,
    center_fraction=0.5,
    min_valid_samples=10,
):
    """
    Estimate object depth from the central region of a bounding box.

    depth_image:
        2-D NumPy array containing depth in meters.

    bbox:
        [x1, y1, x2, y2] in pixel coordinates.

    center_fraction:
        Fraction of the bounding-box width and height retained around
        its center.

    Returns:
        Median valid depth in meters, or None when too few valid
        depth samples are available.
    """

    x1, y1, x2, y2 = map(float, bbox)

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    width = (x2 - x1) * center_fraction
    height = (y2 - y1) * center_fraction

    inner_x1 = max(0, int(round(center_x - width / 2.0)))
    inner_x2 = min(depth_image.shape[1], int(round(center_x + width / 2.0)))

    inner_y1 = max(0, int(round(center_y - height / 2.0)))
    inner_y2 = min(depth_image.shape[0], int(round(center_y + height / 2.0)))

    region = depth_image[inner_y1:inner_y2, inner_x1:inner_x2]

    # Gazebo depth is float32 in meters. Ignore NaN, infinity,
    # zero, and negative measurements.
    valid_depths = region[np.isfinite(region) & (region > 0.0)]

    if valid_depths.size < min_valid_samples:
        return None

    return float(np.median(valid_depths))


def back_project_pixel(u, v, depth):
    """
    Convert an image pixel and its depth into camera optical coordinates.
    """

    x_optical = ((u - CX) * depth) / FX
    y_optical = ((v - CY) * depth) / FY
    z_optical = depth

    return np.array(
        [x_optical, y_optical, z_optical],
        dtype=float,
    )


def optical_to_body(point_optical):
    """
    Convert camera optical axes to ROS body axes.

    Optical:
        z forward
        x right
        y down

    ROS body:
        x forward
        y left
        z up
    """

    x_o, y_o, z_o = point_optical

    return np.array(
        [
            z_o,
            -x_o,
            -y_o,
        ],
        dtype=float,
    )


def camera_to_base(point_camera_body):
    """
    Apply the fixed camera-to-base_link translation supplied
    by the assignment.
    """

    return point_camera_body + CAMERA_TRANSLATION


def base_to_map(point_base, robot_x, robot_y, robot_yaw):
    """
    Transform a point from base_link into the map frame using
    the synchronized robot pose.
    """

    cos_yaw = math.cos(robot_yaw)
    sin_yaw = math.sin(robot_yaw)

    rotation = np.array(
        [
            [cos_yaw, -sin_yaw, 0.0],
            [sin_yaw,  cos_yaw, 0.0],
            [0.0,      0.0,     1.0],
        ],
        dtype=float,
    )

    robot_translation = np.array(
        [robot_x, robot_y, 0.0],
        dtype=float,
    )

    return rotation @ point_base + robot_translation


def detection_to_world_frame(
    u,
    v,
    depth,
    robot_x,
    robot_y,
    robot_yaw,
):
    """
    Transform a detected pixel into the same world/reference
    frame used by the supplied robot pose.

    If robot_x, robot_y, robot_yaw are expressed in odom,
    the returned point is in odom.

    If the robot pose has first been transformed into map,
    the returned point is in map.
    """

    point_optical = back_project_pixel(
        u,
        v,
        depth,
    )

    point_camera_body = optical_to_body(
        point_optical
    )

    point_base = camera_to_base(
        point_camera_body
    )

    point_world = base_to_map(
        point_base,
        robot_x,
        robot_y,
        robot_yaw,
    )

    return point_world
def odom_to_map(point_odom, map_to_odom_translation, map_to_odom_yaw):
    """
    Transform a 3D point from the odom frame into the map frame.

    T_map_point = T_map_odom * T_odom_point
    """
    x_o, y_o, z_o = point_odom
    tx, ty, tz = map_to_odom_translation

    cos_yaw = math.cos(map_to_odom_yaw)
    sin_yaw = math.sin(map_to_odom_yaw)

    x_m = cos_yaw * x_o - sin_yaw * y_o + tx
    y_m = sin_yaw * x_o + cos_yaw * y_o + ty
    z_m = z_o + tz

    return np.array([x_m, y_m, z_m], dtype=float)
