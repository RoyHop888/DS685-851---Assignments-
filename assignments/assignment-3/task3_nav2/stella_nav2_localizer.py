from pathlib import Path
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import Buffer, TransformListener, TransformBroadcaster

ALIGNMENT = str(Path(__file__).resolve().parent / "config/map_to_stella_alignment.npy")

def quat_to_matrix(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])

def pose_matrix(position, orientation):
    T = np.eye(4)
    T[:3,:3] = quat_to_matrix(orientation)
    T[:3,3] = position
    return T

def yaw(T):
    return math.atan2(T[1,0], T[0,0])

def planar(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    T = np.eye(4)
    T[:3,:3] = [[c,-s,0],[s,c,0],[0,0,1]]
    T[:3,3] = [x,y,0]
    return T

class StellaNav2Localizer(Node):
    def __init__(self):
        super().__init__("stella_nav2_localizer")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.declare_parameter("broadcast_tf", False)
        self.alignment = np.load(ALIGNMENT)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            PoseStamped, "/stella_vslam/base_pose", self.on_pose, 10
        )
        self.count = 0
        self.get_logger().info("StellaVSLAM localizer ready; TF broadcast disabled by default")

    def on_pose(self, msg):
        try:
            p = msg.pose.position
            q = msg.pose.orientation
            T_slam_base = pose_matrix(
                [p.x,p.y,p.z], [q.x,q.y,q.z,q.w]
            )
            T_map_base = self.alignment @ T_slam_base

            odom = self.buffer.lookup_transform(
                "odom", "base_footprint", Time()
            )
            t = odom.transform.translation
            r = odom.transform.rotation
            T_odom_base = pose_matrix(
                [t.x,t.y,t.z], [r.x,r.y,r.z,r.w]
            )

            # Nav2 uses planar localization.
            T_map_base_2d = planar(
                T_map_base[0,3], T_map_base[1,3], yaw(T_map_base)
            )
            T_map_odom = T_map_base_2d @ np.linalg.inv(T_odom_base)

            x, y = T_map_odom[0,3], T_map_odom[1,3]
            a = yaw(T_map_odom)
            self.count += 1

            if self.count % 5 == 0:
                self.get_logger().info(
                    f"map->odom: x={x:.4f}, y={y:.4f}, yaw={math.degrees(a):.2f} deg"
                )

            if self.get_parameter("broadcast_tf").value:
                tf = TransformStamped()
                tf.header.stamp = self.get_clock().now().to_msg()
                tf.header.frame_id = "map"
                tf.child_frame_id = "odom"
                tf.transform.translation.x = float(x)
                tf.transform.translation.y = float(y)
                tf.transform.rotation.z = math.sin(a/2)
                tf.transform.rotation.w = math.cos(a/2)
                self.broadcaster.sendTransform(tf)

        except Exception as e:
            self.get_logger().warning(f"Localization update skipped: {e}")

def main():
    rclpy.init()
    node = StellaNav2Localizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
