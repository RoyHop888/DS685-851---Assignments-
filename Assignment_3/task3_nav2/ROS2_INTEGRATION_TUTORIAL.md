# Task 3: StellaVSLAM and ROS 2 Nav2 Integration Tutorial

## Environment
- ROS 2 Jazzy
- Gazebo TurtleBot simulation
- StellaVSLAM RGB-D tracking
- Zenoh messaging
- Nav2 navigation stack

## Integration Procedure

1. Start the TurtleBot simulation:
   `cd /home/roy/turtlebot-maze && docker compose up -d demo-world-house`

2. Verify Nav2:
   `docker exec turtlebot-maze-demo-world-house-1 bash -lc 'source /opt/ros/jazzy/setup.bash && source /overlay_ws/install/setup.bash && ros2 lifecycle get /bt_navigator'`

3. Start StellaVSLAM RGB-D tracking using the existing bridge:
   `cd /home/roy/turtlebot-maze && PATH="$PWD/slam/bin:$PATH" python3 slam/slam_bridge.py --connect tcp/localhost:7447 --vocab /tmp/orb_vocab.fbow`

4. Convert StellaVSLAM camera poses to robot-base poses using `slam/base_pose_bridge.py`.

5. Forward robot-base poses to ROS 2 using `slam/ros2_pose_bridge.py`, publishing `/stella_vslam/base_pose`.

6. The localization adapter `task3_nav2/stella_nav2_localizer.py` uses `config/map_to_stella_alignment.npy` to calculate the map-to-odom transform.

7. Verify pose messages, transform consistency, and Nav2 readiness before attempting navigation. Do not enable competing map-to-odom broadcasters.

## Recorded Results
- Nav2 navigator confirmed active (`active [3]`).
- Earlier testing confirmed StellaVSLAM pose messages reached ROS 2.
- A previous Nav2 navigation goal succeeded.
- RGB-D frames reached StellaVSLAM during the latest run.

## Limitations
StellaVSLAM repeatedly lost tracking during the latest run.
The previous successful Nav2 goal does not independently prove stable StellaVSLAM-driven localization.
A complete live demonstration of stable StellaVSLAM-driven Nav2 navigation has not been verified.

## Supporting Evidence
- `results/stella_ros2_integration.md`
- `results/stella_nav2_navigation_success.md`
- `stella_nav2_localizer.py`
- `config/map_to_stella_alignment.npy`

## Video
YouTube: https://youtu.be/7CYUnWHZ1I0

The approved narrated assignment presentation is included separately in the submission.
