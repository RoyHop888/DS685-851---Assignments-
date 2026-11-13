# Assignment 3 — Visual SLAM, StellaVSLAM, and Nav2

## Project Overview

This assignment investigates visual simultaneous localization and mapping (SLAM) through three tasks:

1. Implementing visual odometry from first principles.
2. Running StellaVSLAM on KITTI and a personally recorded indoor video.
3. Integrating visual SLAM experiments with a ROS 2 TurtleBot navigation environment.

Environment: Ubuntu under WSL2, Docker, ROS 2 Jazzy, Gazebo, Python, OpenCV, StellaVSLAM, and Nav2.

## Task 1 — Visual Odometry from First Principles

A custom Python implementation processes consecutive KITTI Sequence 00 images using ORB feature detection and matching to estimate camera motion.

The initial experiment implements feature-based visual odometry. A subsequent incremental visual SLAM implementation adds persistent 3D landmarks, PnP camera localization, and experimental local bundle adjustment, as documented in the later Task 1 section. Global loop closure and pose-graph optimization were not verified.

### Evaluation

- Dataset: KITTI Sequence 00
- Evaluated poses: 100
- Alignment: Sim(3)
- Alignment scale: 1.049256
- ATE RMSE: 2.0658 m
- Mean error: 1.6930 m
- Median error: 1.3651 m

### Evidence

- `task1_vslam/vslam.py`
- `task1_vslam/track.py`
- `task1_vslam/results/estimated_trajectory_scaled.txt`
- `task1_vslam/results/trajectory_comparison_final.png`
- `task1_vslam/results/trajectory_evaluation.txt`

## Task 2 — StellaVSLAM

### KITTI Experiment

StellaVSLAM was run on KITTI Sequence 00, producing estimated camera trajectories and keyframes.

Evaluation results:

- Matched poses: 4,518
- Recorded keyframes: 1,744
- Sim(3) alignment scale: 14.863231
- ATE RMSE: 5.1791 m
- Mean error: 4.4731 m
- Median error: 3.9431 m

These metrics evaluate a substantially longer trajectory than Task 1. Directly comparing the two RMSE values does not establish which implementation is more accurate under equivalent conditions.

### Indoor Video Experiment

StellaVSLAM was tested using a personally recorded indoor video
captured with a Samsung Galaxy S24 rear 1x camera.

- Video: `task2_stellavslam/data/indoor_v2.mp4`
- Resolution: 848 x 478 pixels
- Duration: approximately 35.19 seconds
- Camera setup: monocular

An earlier indoor experiment recorded 556 trajectory poses and
79 keyframes. A subsequent saved-map reconstruction produced
31 keyframes and 747 three-dimensional landmarks.

The saved-map reconstruction was independently inspected, and
the camera trajectory was extracted and visualized. Its total
trajectory length was approximately 0.31979 in arbitrary monocular
units. Tracking was incomplete, so this result is a partial
reconstruction rather than a complete indoor map.

#### Camera Calibration Experiment

A printed checkerboard containing 9 x 6 internal corners was
recorded using the phone's video mode.

Ten diverse detected frames were used for calibration.

- fx: 1125.559 pixels
- fy: 1128.270 pixels
- cx: 410.624 pixels
- cy: 220.379 pixels
- RMS reprojection error: 0.20217 pixels
- Even/odd focal-length difference: 1.492%

The measured calibration was tested using a separate StellaVSLAM
configuration. Initialization succeeded multiple times, but
tracking losses caused repeated resets. The final calibrated
run saved zero keyframes and zero landmarks.

The earlier estimated-intrinsics configuration, using
fx = fy = 650 pixels, produced the stronger saved reconstruction
and was retained as the baseline.

The measured calibration's low reprojection error does not
establish successful SLAM tracking. The precise reason for
the tracking difference remains unverified. Possible factors
include camera-model sensitivity, stabilization or crop
differences, and limited visual parallax.

The smartphone recording also differs from the assignment's
specified UVC webcam setup.

### Evidence

- `task2_stellavslam/results/frame_trajectory.txt`
- `task2_stellavslam/results/keyframe_trajectory.txt`
- `task2_stellavslam/results/trajectory_evaluation.txt`
- `task2_stellavslam/results/stella_trajectory_comparison.png`
- `task2_stellavslam/results/indoor_v2/indoor_trajectory_3d.png`
- `task2_stellavslam/config/indoor_v2.yaml`

- `task2_stellavslam/results/indoor_v2/indoor_3d_reconstruction.png`
- `task2_stellavslam/results/indoor_v2/indoor_camera_trajectory_zoomed_corrected.png`
- `task2_stellavslam/calibration/video_calibration/stable_video_calibration.json`
- `task2_stellavslam/config/indoor_v2_calibrated.yaml`
- `task2_stellavslam/results_camera_calibration_comparison.md`

## Task 3 — ROS 2 Nav2 and Live StellaVSLAM

### Navigation Environment

A TurtleBot simulation was run in Gazebo with ROS 2 Jazzy and Nav2.

The following Nav2 components were confirmed active:

- Map server
- AMCL localization
- Planner server
- Controller server
- Behavior-tree navigator

The planner successfully computed a path. Two navigation actions subsequently completed with status `SUCCEEDED` and error code `0`.

A runtime increase of the Nav2 behavior-tree action-server timeout to 2000 ms resolved an earlier goal acknowledgement timeout.

### Live Visual SLAM Experiment

A custom bridge synchronized Gazebo RGB and depth images and forwarded RGB-D frames to StellaVSLAM.

The bridge also published StellaVSLAM pose messages through Zenoh.

Observed results:

- More than 459 synchronized RGB-D frames were received.
- A StellaVSLAM map was initialized.
- Valid pose messages were published.
- A recorded set of 15 consecutive poses had identical translations.

### Integration Limitation

The initial successful Nav2 navigation tests used AMCL localization. A later integration test used the StellaVSLAM localization bridge with AMCL TF broadcasting disabled and achieved a successful navigation goal.

During an early test, the recorded StellaVSLAM poses did not demonstrate changing visual localization. Subsequently, a StellaVSLAM-to-Nav2 localization interface was implemented and a navigation goal succeeded. Independent localization accuracy and long-term robustness remain unverified.

Therefore, the final experiment demonstrates a working StellaVSLAM-to-Nav2 localization bridge and a successful navigation action in simulation. The result does not establish independent global localization accuracy or sustained reliability.

### Evidence

- `task3_nav2/results/moving_robot_slam.log`
- `task3_nav2/results/live_slam_poses.jsonl`
- `task3_nav2/source/slam_bridge.py`
- `task3_nav2/source/run_slam.cc`
- `task3_nav2/config/nav2_params.yaml`

## Discussion

The custom visual odometry implementation produced a trajectory from KITTI images, while StellaVSLAM processed a full KITTI sequence and an indoor recording.

The results illustrate challenges including monocular scale ambiguity, camera calibration, feature tracking, and the differences between producing visual pose estimates and integrating those estimates into a navigation system.

Nav2 successfully performed map-based navigation using AMCL in initial tests. A subsequent experiment connected StellaVSLAM poses to Nav2 through a localization bridge and achieved a successful navigation action. Independent accuracy, timestamp synchronization, and long-term reliability require further validation.

## Conclusion

The assignment produced a working custom visual odometry prototype, evaluated StellaVSLAM trajectories on KITTI and an indoor video, and demonstrated successful ROS 2 Nav2 navigation in simulation.

A StellaVSLAM-to-Nav2 localization bridge was implemented and achieved a successful navigation goal in simulation. Independent localization accuracy and long-term robustness remain unverified.

## Live StellaVSLAM to ROS 2 Integration

The live RGB-D StellaVSLAM pipeline was extended with a robot-pose
converter and a ROS 2 publisher. A valid PoseStamped message was
received on `/stella_vslam/base_pose`.

This initial experiment demonstrated live pose transport into ROS 2, but did not yet replace AMCL as Nav2's localization source. A subsequent integration test, documented below, enabled the StellaVSLAM localization bridge, disabled AMCL TF broadcasting, and achieved a successful Nav2 navigation goal. Independent localization accuracy and long-term robustness remain unverified.

Evidence: `task3_nav2/results/stella_ros2_integration.md`.

## Final StellaVSLAM–Nav2 Integration Validation

A StellaVSLAM-to-Nav2 localization bridge was implemented and
tested in the Gazebo TurtleBot simulation. The navigation test
succeeded, although independent visual localization accuracy
and long-term integration robustness were not established.

A custom ROS 2 localization bridge converts StellaVSLAM poses into
the Nav2 map coordinate system and publishes the `map -> odom`
transform. During the navigation test, AMCL's TF broadcasting was
disabled, and StellaVSLAM's TF broadcasting was enabled.

### Verified navigation results

- Navigation goal: `(1.03, 0.60)` in the `map` frame.
- Goal accepted by Nav2.
- Navigation action status: `SUCCEEDED`.
- Navigation error code: `0`.
- Initial odometry: `(0.550046, -0.030438)` m.
- Final odometry: `(0.734352, -0.194796)` m.
- Measured robot displacement: approximately **0.247 m**.

The change in Gazebo odometry confirms that the robot physically
moved during autonomous navigation. This goes beyond merely
accepting a navigation goal.

### Integration files

- `task3_nav2/stella_nav2_localizer.py`
- `task3_nav2/config/map_to_stella_alignment.npy`
- `task3_nav2/results/stella_nav2_navigation_success.md`

### Remaining limitations

The initial coordinate alignment used an AMCL reference pose.
This experiment demonstrates functional integration in simulation,
not independent global localization accuracy or long-term robustness.
The StellaVSLAM pose stream and Nav2 TF timestamps also require
careful synchronization.

## Task 1: Explicit 3D Landmark Triangulation

To satisfy the assignment's explicit 3D landmark reconstruction
requirement, an additional triangulation stage was implemented.

The script `task1_vslam/triangulate_landmarks.py` uses ORB feature
matching between KITTI sequence 00 frames 000000 and 000001,
estimates the essential matrix with RANSAC, and recovers relative
camera rotation and translation.

The camera projection matrices are constructed from the calibrated
intrinsic matrix and recovered relative pose. OpenCV's
`cv2.triangulatePoints()` reconstructs homogeneous 3D landmarks,
which are converted into Euclidean coordinates.

The implementation filters non-finite landmarks and points behind
either camera.

### Verified results

- ORB feature matches: 926
- Recovered pose inliers: 568
- Valid triangulated 3D landmarks: 568
- Output: `task1_vslam/results/triangulated_landmarks_frame_000000_000001.csv`
- Coordinate system: first camera
- Scale: arbitrary monocular baseline

All four requested first-principles components are implemented:
ORB feature detection and matching, essential matrix estimation
and decomposition, 3D landmark triangulation, and camera
trajectory estimation.

The triangulation stage was validated on one image pair.
It does not constitute a persistent globally optimized landmark map.
The trajectory tracker also uses KITTI ground-truth step distances
to supply metric translation scale; this is an evaluation aid,
not independently estimated monocular scale.

## Task 1 — Incremental Monocular Visual SLAM

### Implementation

A persistent monocular visual SLAM pipeline was implemented in
`task1_vslam/full_slam/`.

The system uses ORB feature matching, essential-matrix RANSAC,
3D landmark triangulation, PnP RANSAC camera localization,
and Levenberg-Marquardt pose refinement.

The landmark map stores 3D positions and corresponding 2D
observations across frames.

Unlike the original visual odometry experiment, this incremental
reconstruction does not use KITTI ground-truth translation
distances. Monocular reconstruction scale remains arbitrary.

### Verified Incremental Mapping Results

- Dataset: KITTI sequence 00
- Tested frames: 0 through 20
- Initial persistent landmarks: 269
- Landmarks after frame 3: 632
- Landmarks after frame 4: 915
- Final landmarks after frame 20: 4,798
- Estimated camera positions: 19 (frames 2 through 20)
- Minimum PnP inliers across frames 5 through 20: 155
- Ground-truth poses used for reconstruction: No

The saved bundle adjustment input contains 19 camera poses,
4,798 landmarks, and 12,795 image observations.

### Trajectory Evaluation

The estimated trajectory was compared with KITTI ground truth
using Sim(3) alignment.

- Absolute trajectory error RMSE: 0.391534 m
- Mean aligned position error: 0.349398 m
- Median aligned position error: 0.344674 m
- Maximum aligned position error: 0.736027 m
- Alignment scale: 0.946708

Ground truth was used only for evaluation.

These measurements cover a short 19-pose segment, not the
complete KITTI sequence.

### Local Bundle Adjustment

Local bundle adjustment was implemented using SciPy nonlinear
least squares, sparse Jacobian structure, Huber robust loss,
and Jacobian-based parameter scaling.

The experiment used frames 18–20, with 120 three-view
landmarks and 360 image observations.

The best measured reprojection RMSE decreased from
1.37550 pixels to 0.60655 pixels, an improvement of
approximately 55.90%.

A fixed-baseline experiment reduced the error to
0.65926 pixels.

Neither optimizer run reached convergence before its
400-function-evaluation limit.

Therefore, bundle adjustment demonstrated substantial
reprojection-error reduction, but convergence and improved
global trajectory accuracy were not verified.

A geometry diagnostic found that many landmarks had
small triangulation angles, potentially contributing
to poor numerical conditioning.

### Limitations

The incremental mapper was validated through frame 20,
not across the complete KITTI sequence.

Persistent mapping, camera localization, triangulation,
and experimental local bundle adjustment were implemented.

Global loop closure and pose-graph optimization were not
verified.

The original ground-truth-assisted visual odometry tracker
and the newer ground-truth-independent incremental mapper
are separate experiments.


## Task 2 YouTube Demonstration

https://youtu.be/7CYUnWHZ1I0
