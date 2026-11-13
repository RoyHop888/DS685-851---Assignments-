#!/usr/bin/env python3
"""
Zenoh-based stella_vslam SLAM bridge.

Subscribes to ROS 2 camera images bridged via zenoh-bridge-ros2dds,
streams raw frames to the stella_vslam run_slam driver via stdin
(no files — eliminates the PNG race condition), and publishes tracking
status and pose estimates back over Zenoh.

Two modes (--mode):

  monocular  Subscribe to colour only.  Wire format per frame:
               [uint32 width][uint32 height][uint32 channels]
               [width * height * channels bytes BGR, uint8]

  rgbd       Subscribe to colour + depth.  Wire format per frame pair:
               Colour: [uint32 w][uint32 h][uint32 ch=3][BGR bytes, uint8]
               Depth:  [uint32 w][uint32 h][uint32 ch=1][float32 metres]
             Depth is normalised to float32 metres in this bridge before
             sending, so run_slam.cc always receives float32 metres and
             the YAML depthmap_factor should be 1.0.

Pattern matches detector/object_detector.py.
"""

import argparse
import json
import signal
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import zenoh
from dataclasses import dataclass as _dataclass

def dataclass(cls):
    # Python 3.14 / pycdr2 annotation compatibility
    if not cls.__annotations__ and hasattr(cls, "__annotate__"):
        cls.__annotations__ = cls.__annotate__(1)
    return _dataclass(cls)

from pycdr2 import IdlStruct
from pycdr2.types import int32, uint8, uint32
from typing import List


# CDR struct matching sensor_msgs/msg/Image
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


class SlamBridge:
    def __init__(self, args):
        self.args = args
        self.frame_count = 0
        self.last_frame_time = 0.0
        self.min_interval = 1.0 / args.max_fps
        self.running = True

        # Latest depth frame and pending RGB frame for RGBD pairing.
        self._latest_depth = None
        self._pending_rgb = None
        self._depth_lock = threading.Lock()
        self._rgb_frames = {}
        self._depth_frames = {}

        # Serialise writes to run_slam's stdin from callback threads
        self._stdin_lock = threading.Lock()

        # Open Zenoh session
        conf = zenoh.Config()
        if args.connect:
            conf.insert_json5("connect/endpoints", json.dumps([args.connect]))

        self.session = zenoh.open(conf)
        self.pose_pub = self.session.declare_publisher(args.pose_key)
        self.status_pub = self.session.declare_publisher(args.status_key)

        # Start stella_vslam subprocess (frames delivered via stdin pipe)
        self.slam_proc = self._start_slam()

        # Read pose output from run_slam stdout in background thread
        self._pose_thread = threading.Thread(target=self._read_poses, daemon=True)
        self._pose_thread.start()

        # Forward run_slam stderr to our stderr (so it appears in docker logs)
        self._stderr_thread = threading.Thread(target=self._forward_stderr, daemon=True)
        self._stderr_thread.start()

        # Subscribe to colour images
        self.image_sub = self.session.declare_subscriber(
            args.image_key, self._image_callback
        )

        # Subscribe to depth images in RGBD mode
        self.depth_sub = None
        if args.mode == "rgbd":
            self.depth_sub = self.session.declare_subscriber(
                args.depth_key, self._depth_callback
            )

        print("SLAM bridge running.")
        print(f"  Mode:       {args.mode}")
        print(f"  Image key:  {args.image_key}")
        if args.mode == "rgbd":
            print(f"  Depth key:  {args.depth_key}")
        print(f"  Pose key:   {args.pose_key}")
        print(f"  Status key: {args.status_key}")
        print(f"  Config:     {args.config}")

    def _start_slam(self):
        """Start run_slam C++ driver with stdin=PIPE."""
        cmd = [
            "run_slam",
            "-v", self.args.vocab,
            "-c", self.args.config,
            "--mode", self.args.mode,
            "--map-db-out", "/tmp/slam_map.msg",
        ]
        print(f"Starting run_slam: {' '.join(cmd)}")
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def _forward_stderr(self):
        """Forward run_slam stderr to our stderr so it appears in docker logs."""
        for line in self.slam_proc.stderr:
            sys.stderr.write(line.decode())
            sys.stderr.flush()

    def _read_poses(self):
        """Read JSON pose lines from run_slam stdout and publish via Zenoh.

        run_slam writes both structured JSON pose records and plain-text log
        messages to stdout.  Only valid JSON is published; log lines are
        forwarded to stderr so they appear in docker logs without polluting
        the Zenoh pose topic.
        """
        for line in self.slam_proc.stdout:
            if not self.running:
                break
            line = line.decode().strip()
            if not line:
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                sys.stderr.write(f"[run_slam stdout] {line}\n")
                sys.stderr.flush()
                continue
            self.pose_pub.put(line.encode())

    # ------------------------------------------------------------------
    # Depth handling (RGBD mode only)
    # ------------------------------------------------------------------

    def _decode_depth_to_float32_metres(self, img_msg) -> np.ndarray | None:
        """Decode a sensor_msgs/Image depth frame to float32 metres.

        Supports:
          32FC1  — Gazebo rgbd_camera depth (already float32 metres)
          16UC1 / mono16 — RealSense D435i depth (uint16 millimetres)
        """
        raw = bytes(img_msg.data)
        enc = img_msg.encoding
        h, w = img_msg.height, img_msg.width

        if enc == "32FC1":
            return np.frombuffer(raw, dtype=np.float32).reshape(h, w).copy()

        if enc in ("16UC1", "mono16"):
            depth_mm = np.frombuffer(raw, dtype=np.uint16).reshape(h, w)
            return (depth_mm.astype(np.float32) / 1000.0)

        print(f"Unsupported depth encoding: {enc}")
        return None

    def _depth_callback(self, sample):
        """Cache depth by ROS2 sensor timestamp."""
        if not self.running:
            return
        try:
            msg = Image.deserialize(bytes(sample.payload))
            depth = self._decode_depth_to_float32_metres(msg)
            if depth is None:
                return
            stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            with self._depth_lock:
                self._depth_frames[stamp] = depth
                self._match_frames_locked()
        except Exception as e:
            print(f"Depth callback error: {e}", flush=True)

    def _image_callback(self, sample):
        """Cache RGB by ROS2 sensor timestamp."""
        if not self.running:
            return
        try:
            msg = Image.deserialize(bytes(sample.payload))
            if msg.encoding not in ("rgb8", "bgr8"):
                return
            frame = np.frombuffer(
                bytes(msg.data), dtype=np.uint8
            ).reshape(msg.height, msg.width, 3)
            if msg.encoding == "rgb8":
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            with self._depth_lock:
                self._rgb_frames[stamp] = frame.tobytes()
                self._match_frames_locked()
        except Exception as e:
            print(f"RGB callback error: {e}", flush=True)

    def _match_frames_locked(self):
        """Forward only RGB-D pairs with identical sensor timestamps."""
        common = self._rgb_frames.keys() & self._depth_frames.keys()
        for stamp in sorted(common):
            rgb = self._rgb_frames.pop(stamp)
            depth = self._depth_frames.pop(stamp)
            now = time.monotonic()
            if now - self.last_frame_time < self.min_interval:
                continue
            self.last_frame_time = now

            h, w = depth.shape
            colour_bytes = struct.pack("<III", w, h, 3) + rgb
            depth_bytes = struct.pack("<III", w, h, 1) + depth.tobytes()

            with self._stdin_lock:
                try:
                    self.slam_proc.stdin.write(colour_bytes + depth_bytes)
                    self.slam_proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    self.running = False
                    return

            self.frame_count += 1
            print(f"MATCHED RGBD FRAME #{self.frame_count}", flush=True)

        # Bound memory usage if either stream temporarily stops.
        for cache in (self._rgb_frames, self._depth_frames):
            while len(cache) > 20:
                del cache[min(cache)]

    def run(self):
        """Main loop."""
        try:
            while self.running:
                if self.slam_proc.poll() is not None:
                    print(
                        f"run_slam exited with code {self.slam_proc.returncode}",
                        file=sys.stderr,
                    )
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self):
        """Clean shutdown."""
        self.running = False
        print("Shutting down SLAM bridge...")

        if self.slam_proc and self.slam_proc.stdin:
            try:
                self.slam_proc.stdin.close()
            except OSError:
                pass

        if self.slam_proc and self.slam_proc.poll() is None:
            self.slam_proc.terminate()
            try:
                self.slam_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.slam_proc.kill()

        self.image_sub.undeclare()
        if self.depth_sub is not None:
            self.depth_sub.undeclare()
        self.pose_pub.undeclare()
        self.status_pub.undeclare()
        self.session.close()

        print("SLAM bridge stopped.")


def main():
    parser = argparse.ArgumentParser(description="Zenoh stella_vslam SLAM Bridge")
    parser.add_argument(
        "-e", "--connect", type=str, default="",
        help="Zenoh endpoint to connect to (empty = multicast)",
    )
    parser.add_argument(
        "--mode", choices=["monocular", "rgbd"], default="rgbd",
        help="SLAM mode: monocular (colour only) or rgbd (colour + depth)",
    )
    parser.add_argument(
        "--image-key", type=str,
        default="camera/color/image_raw",
        help="Zenoh key for colour images (zenoh-bridge-ros2dds strips the rt/ DDS prefix)",
    )
    parser.add_argument(
        "--depth-key", type=str,
        default="camera/depth/image_rect_raw",
        help="Zenoh key for depth images (RGBD mode only)",
    )
    parser.add_argument(
        "--pose-key", type=str, default="tb/slam/pose",
        help="Zenoh key to publish pose estimates",
    )
    parser.add_argument(
        "--status-key", type=str, default="tb/slam/status",
        help="Zenoh key to publish tracking status",
    )
    parser.add_argument(
        "-c", "--config", type=str,
        default="/slam/config/turtlebot_realsense.yaml",
        help="stella_vslam camera config YAML",
    )
    parser.add_argument(
        "-v", "--vocab", type=str,
        default="/slam/vocab/orb_vocab.fbow",
        help="Path to ORB vocabulary file",
    )
    parser.add_argument(
        "--max-fps", type=float, default=5.0,
        help="Maximum frame processing rate in Hz",
    )
    args = parser.parse_args()

    bridge = SlamBridge(args)

    signal.signal(signal.SIGTERM, lambda s, f: bridge.shutdown())
    bridge.run()


if __name__ == "__main__":
    main()
