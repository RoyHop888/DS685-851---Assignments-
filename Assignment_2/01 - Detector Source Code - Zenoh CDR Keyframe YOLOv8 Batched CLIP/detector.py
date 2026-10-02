import base64
import json
import math
import time
import uuid
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
import torch
import zenoh

from PIL import Image as PILImage
from pycdr2 import IdlStruct
from pycdr2.types import uint8, uint32, int32, float64
from ultralytics import YOLO

from localization import (
    median_depth_from_bbox,
    detection_to_world_frame,
)


# ---------------------------------------------------------
# Assignment configuration
# ---------------------------------------------------------

COLOR_KEY = "camera/color/image_raw"
DEPTH_KEY = "camera/depth/image_rect_raw"
ODOM_KEY = "odom"
DETECTION_KEY = "tb/detections"

MAX_FPS = 10.0

KEYFRAME_DISTANCE = 0.5
KEYFRAME_ANGLE = math.radians(15.0)

YOLO_MODEL = "yolov8n.pt"
YOLO_CONFIDENCE = 0.30

SYNC_TOLERANCE = 0.200  # 200 ms

DEPTH_CENTER_FRACTION = 0.50

FX = 277.13
FY = 277.13
CX = 160.0
CY = 120.0


# ---------------------------------------------------------
# ROS 2 CDR message definitions
# ---------------------------------------------------------

@dataclass
class Time(IdlStruct, typename="builtin_interfaces/msg/Time"):
    sec: int32
    nanosec: uint32


@dataclass
class Header(IdlStruct, typename="std_msgs/msg/Header"):
    stamp: Time
    frame_id: str


@dataclass
class Image(IdlStruct, typename="sensor_msgs/msg/Image"):
    header: Header
    height: uint32
    width: uint32
    encoding: str
    is_bigendian: uint8
    step: uint32
    data: List[uint8]


@dataclass
class Point(IdlStruct, typename="geometry_msgs/msg/Point"):
    x: float64
    y: float64
    z: float64


@dataclass
class Quaternion(IdlStruct, typename="geometry_msgs/msg/Quaternion"):
    x: float64
    y: float64
    z: float64
    w: float64


@dataclass
class Pose(IdlStruct, typename="geometry_msgs/msg/Pose"):
    position: Point
    orientation: Quaternion


@dataclass
class PoseWithCovariance(
    IdlStruct,
    typename="geometry_msgs/msg/PoseWithCovariance"
):
    pose: Pose
    covariance: List[float64]


@dataclass
class Twist(IdlStruct, typename="geometry_msgs/msg/Twist"):
    linear: Point
    angular: Point


@dataclass
class TwistWithCovariance(
    IdlStruct,
    typename="geometry_msgs/msg/TwistWithCovariance"
):
    twist: Twist
    covariance: List[float64]


@dataclass
class Odometry(IdlStruct, typename="nav_msgs/msg/Odometry"):
    header: Header
    child_frame_id: str
    pose: PoseWithCovariance
    twist: TwistWithCovariance


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def ros_timestamp(header):
    """Convert a ROS timestamp into seconds."""

    return (
        float(header.stamp.sec)
        + float(header.stamp.nanosec) * 1e-9
    )


def quaternion_to_yaw(q):
    """Extract robot yaw from a quaternion."""

    siny_cosp = 2.0 * (
        q.w * q.z +
        q.x * q.y
    )

    cosy_cosp = 1.0 - 2.0 * (
        q.y * q.y +
        q.z * q.z
    )

    return math.atan2(
        siny_cosp,
        cosy_cosp,
    )


def accept_keyframe(x, y, yaw, previous_pose):
    """
    Accept the first frame, or a new frame after the robot has
    translated >= 0.5 m OR rotated >= 15 degrees.
    """

    if previous_pose is None:
        return True

    previous_x, previous_y, previous_yaw = previous_pose

    distance = math.hypot(
        x - previous_x,
        y - previous_y,
    )

    yaw_difference = math.atan2(
        math.sin(yaw - previous_yaw),
        math.cos(yaw - previous_yaw),
    )

    yaw_difference = abs(yaw_difference)

    return (
        distance >= KEYFRAME_DISTANCE
        or yaw_difference >= KEYFRAME_ANGLE
    )

def decode_color_image(img_msg):
    """Convert a ROS color Image message to an OpenCV BGR image."""

    raw = np.frombuffer(
        bytes(img_msg.data),
        dtype=np.uint8,
    )

    encoding = img_msg.encoding.lower()

    if encoding == "rgb8":
        image = raw.reshape(
            (img_msg.height, img_msg.width, 3)
        )

        return cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR,
        )

    if encoding == "bgr8":
        return raw.reshape(
            (img_msg.height, img_msg.width, 3)
        )

    raise ValueError(
        f"Unsupported color encoding: {img_msg.encoding}"
    )


def decode_depth_image(img_msg):
    """Convert a ROS depth Image message to meters."""

    encoding = img_msg.encoding.upper()

    if encoding == "32FC1":
        raw = np.frombuffer(
            bytes(img_msg.data),
            dtype=np.float32,
        )

        return raw.reshape(
            (img_msg.height, img_msg.width)
        )

    if encoding == "16UC1":
        raw = np.frombuffer(
            bytes(img_msg.data),
            dtype=np.uint16,
        )

        depth_mm = raw.reshape(
            (img_msg.height, img_msg.width)
        )

        return depth_mm.astype(np.float32) / 1000.0

    raise ValueError(
        f"Unsupported depth encoding: {img_msg.encoding}"
    )


def closest_by_timestamp(target_time, messages):
    """Find the buffered message nearest to a target timestamp."""

    if not messages:
        return None, None

    timestamp, message = min(
        messages,
        key=lambda item: abs(
            item[0] - target_time
        ),
    )

    difference = abs(
        timestamp - target_time
    )

    return message, difference


def synchronized_samples(
    color_msg,
    depth_buffer,
    odom_buffer,
):
    """
    Match color with the nearest depth and odometry samples.

    Reject the keyframe if either synchronized sample differs
    from the color timestamp by more than 200 ms.
    """

    color_time = ros_timestamp(
        color_msg.header
    )

    depth_msg, depth_difference = (
        closest_by_timestamp(
            color_time,
            depth_buffer,
        )
    )

    odom_msg, odom_difference = (
        closest_by_timestamp(
            color_time,
            odom_buffer,
        )
    )

    if depth_msg is None or odom_msg is None:
        return None

    if depth_difference > SYNC_TOLERANCE:
        return None

    if odom_difference > SYNC_TOLERANCE:
        return None

    return depth_msg, odom_msg


# ---------------------------------------------------------
# Detector application
# ---------------------------------------------------------

def main():
    print("Starting semantic object detector...")

    # Load YOLOv8 nano.
    print(f"Loading YOLO model: {YOLO_MODEL}")
    yolo_model = YOLO(YOLO_MODEL)

    # Load CLIP ViT-B/32.
    print("Loading CLIP ViT-B/32...")

    import open_clip

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    clip_model, _, clip_preprocess = (
        open_clip.create_model_and_transforms(

            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
        )    )

    clip_model = clip_model.to(device).eval()

    print(f"CLIP running on: {device}")

    # Buffers used for timestamp synchronization.
    depth_buffer = []
    odom_buffer = []

    MAX_BUFFER_SIZE = 100

    previous_keyframe_pose = None

    run_id = f"run-{uuid.uuid4().hex[:8]}"
    print(f"Run ID: {run_id}")

    keyframe_id = 0

    last_color_time = 0.0
    minimum_interval = 1.0 / MAX_FPS

    # Open Zenoh session.
    session = zenoh.open(zenoh.Config())

    publisher = session.declare_publisher(
        DETECTION_KEY
    )

    print(f"Color:      {COLOR_KEY}")
    print(f"Depth:      {DEPTH_KEY}")
    print(f"Odometry:   {ODOM_KEY}")
    print(f"Publishing: {DETECTION_KEY}")

    def depth_callback(sample):
        try:
            msg = Image.deserialize(
                bytes(sample.payload)
            )

            timestamp = ros_timestamp(
                msg.header
            )

            depth_buffer.append(
                (timestamp, msg)
            )

            if len(depth_buffer) > MAX_BUFFER_SIZE:
                del depth_buffer[
                    :len(depth_buffer) - MAX_BUFFER_SIZE
                ]

        except Exception as exc:
            print(f"Depth message error: {exc}")

    def odom_callback(sample):
        try:
            msg = Odometry.deserialize(
                bytes(sample.payload)
            )

            timestamp = ros_timestamp(
                msg.header
            )

            odom_buffer.append(
                (timestamp, msg)
            )

            if len(odom_buffer) > MAX_BUFFER_SIZE:
                del odom_buffer[
                    :len(odom_buffer) - MAX_BUFFER_SIZE
                ]

        except Exception as exc:
            print(f"Odometry message error: {exc}")

    def color_callback(sample):
        nonlocal previous_keyframe_pose
        nonlocal keyframe_id
        nonlocal last_color_time

        # Limit processing to at most 10 Hz.
        now = time.monotonic()

        if now - last_color_time < minimum_interval:
            return

        last_color_time = now

        try:
            color_msg = Image.deserialize(
                bytes(sample.payload)
            )

        except Exception as exc:
            print(f"Color message error: {exc}")
            return

        # Synchronize color, depth, and odometry.
        synchronized = synchronized_samples(
            color_msg,
            depth_buffer,
            odom_buffer,
        )

        if synchronized is None:
            return

        depth_msg, odom_msg = synchronized

        position = odom_msg.pose.pose.position
        orientation = odom_msg.pose.pose.orientation

        robot_x = float(position.x)
        robot_y = float(position.y)
        robot_yaw = quaternion_to_yaw(
            orientation
        )

        current_pose = (
            robot_x,
            robot_y,
            robot_yaw,
        )

        # Accept only a new keyframe after sufficient motion.
        if not accept_keyframe(
            robot_x,
            robot_y,
            robot_yaw,
            previous_keyframe_pose,
        ):
            return

        # Update previous pose only AFTER accepting the frame.
        previous_keyframe_pose = current_pose
        keyframe_id += 1

        print(
            f"Accepted keyframe {keyframe_id}: "
            f"x={robot_x:.2f}, "
            f"y={robot_y:.2f}, "
            f"yaw={math.degrees(robot_yaw):.1f} deg"
        )
        # Decode synchronized color and depth images.
        try:
            color_image = decode_color_image(color_msg)
            depth_image = decode_depth_image(depth_msg)

        except Exception as exc:
            print(f"Image decoding error: {exc}")
            return

        # Run YOLOv8 on this accepted keyframe.
        try:
            results = yolo_model.predict(
                source=color_image,
                conf=YOLO_CONFIDENCE,
                verbose=False,
            )

        except Exception as exc:
            print(f"YOLO inference error: {exc}")
            return

        detections = []
        clip_crops = []
        detection_records = []

        image_height, image_width = color_image.shape[:2]

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

                x1 = max(0, min(int(x1), image_width - 1))
                y1 = max(0, min(int(y1), image_height - 1))
                x2 = max(0, min(int(x2), image_width))
                y2 = max(0, min(int(y2), image_height))

                if x2 <= x1 or y2 <= y1:
                    continue

                confidence = float(
                    box.conf[0].detach().cpu().item()
                )

                class_id = int(
                    box.cls[0].detach().cpu().item()
                )

                class_name = yolo_model.names[class_id]

                # Use the center of the bounding box for
                # back-projection.
                u = (x1 + x2) / 2.0
                v = (y1 + y2) / 2.0

                depth = median_depth_from_bbox(
                    depth_image,
                    (x1, y1, x2, y2),
                    center_fraction=DEPTH_CENTER_FRACTION,
                )

                if depth is None:
                    continue

                world_position = detection_to_world_frame(
                    u,
                    v,
                    depth,
                    robot_x,
                    robot_y,
                    robot_yaw,
                )

                crop_bgr = color_image[
                    y1:y2,
                    x1:x2,
                ]

                if crop_bgr.size == 0:
                    continue

                crop_rgb = cv2.cvtColor(
                    crop_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                pil_crop = PILImage.fromarray(crop_rgb)

                clip_crops.append(
                    clip_preprocess(pil_crop)
                )

                detection_records.append(
                    {

                        "det_id": (
                            f"{run_id}_kf{keyframe_id}_d"
                            f"{len(detection_records)}"
                        ),
                        "class": class_name,
                        "embedding_model": (
                            "ViT-B-32/laion2b_s34b_b79k"
                        ),
			"class_id": class_id,
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                        "depth_m": float(depth),
                        "position": [
                            float(world_position[0]),
                            float(world_position[1]),
                            float(world_position[2]),
                        ],
                    }
                )

        # Compute CLIP embeddings for all valid crops together.
        if clip_crops:
            clip_batch = torch.stack(
                clip_crops
            ).to(device)

            with torch.no_grad():
                embeddings = clip_model.encode_image(
                    clip_batch
                )

                embeddings = embeddings / (
                    embeddings.norm(
                        dim=-1,
                        keepdim=True,
                    )
                    + 1e-12
                )

            embeddings = (
                embeddings
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            for record, embedding in zip(
                detection_records,
                embeddings,
            ):
                # ViT-B/32 should produce a 512-D embedding.
                if embedding.shape[0] != 512:
                    print(
                        "Unexpected CLIP embedding dimension: "
                        f"{embedding.shape[0]}"
                    )
                    continue

                embedding_b64 = base64.b64encode(
                    embedding.tobytes()
                ).decode("ascii")

                record["embedding"] = embedding_b64
                record["embedding_dim"] = 512

                detections.append(record)

        envelope = {
            "run_id": run_id,
            "keyframe_id": keyframe_id,
            "timestamp": ros_timestamp(
                color_msg.header
            ),
            "pose_frame": odom_msg.header.frame_id,
            "robot_pose": {
                "x": robot_x,
                "y": robot_y,
                "yaw": robot_yaw,
            },
            "detections": detections,
        }

        publisher.put(
            json.dumps(envelope).encode("utf-8")
        )

        print(
            f"Published keyframe {keyframe_id}: "
            f"{len(detections)} detections "
            f"in frame '{odom_msg.header.frame_id}'"
        )
    # Zenoh subscriptions.
    depth_sub = session.declare_subscriber(
        DEPTH_KEY,
        depth_callback,
    )

    odom_sub = session.declare_subscriber(
        ODOM_KEY,
        odom_callback,
    )

    color_sub = session.declare_subscriber(
        COLOR_KEY,
        color_callback,
    )

    print("Detector subscriptions active.")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nStopping detector...")

    finally:
        color_sub.undeclare()
        depth_sub.undeclare()
        odom_sub.undeclare()
        publisher.undeclare()
        session.close()


if __name__ == "__main__":
    main()
