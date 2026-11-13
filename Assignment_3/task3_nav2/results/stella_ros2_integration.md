# StellaVSLAM to ROS 2 Integration Evidence

## Verified results
- StellaVSLAM RGB-D bridge processes synchronized camera frames.
- Zenoh robot-pose converter publishes `tb/slam/base_pose`.
- ROS 2 bridge publishes `/stella_vslam/base_pose`.
- Message type: `geometry_msgs/msg/PoseStamped`.
- Publisher count: 1.
- A live pose message was successfully received.

## Observed pose
- Frame: `stella_vslam_world`
- Position: (-0.04106595, 0.10542591, 0.04763830)
- Quaternion (x,y,z,w): (0.64379341, -0.28997658, 0.28804652, 0.64689476)

## Limitations
- The SLAM world frame is not yet aligned with Nav2's map frame.
- Nav2 continues using AMCL for localization.
- StellaVSLAM poses are not yet driving Nav2's localization.
- Robot-motion tracking accuracy has not been validated.
- Full StellaVSLAM-driven Nav2 navigation is therefore not demonstrated.
