# Assignment 3 — Task 1
## Visual SLAM from First Principles

### 1. Objective
Implement and evaluate a custom visual localization and mapping
pipeline using camera images and geometric computer vision.

### 2. Dataset
KITTI Odometry Dataset, Sequence 00.

The available sequence contains 4,541 left-camera images.
Experiments were conducted on selected subsets of the sequence.

### 3. Implementation
The Python implementation uses NumPy and OpenCV.

Major components include:

- ORB feature detection and descriptor matching.
- Feature correspondence filtering.
- Camera motion estimation and visual odometry.
- Multi-view feature tracking.
- Triangulation of 3D landmarks.
- Perspective-n-Point camera localization.
- Incremental landmark insertion and observation tracking.
- Local bundle adjustment.
- Camera trajectory evaluation against KITTI ground truth.

### 4. Visual Odometry Evaluation
The initial visual odometry experiment evaluated 100 poses.

Alignment: Sim(3)
ATE RMSE: 2.0658 meters
Mean position error: 1.6930 meters
Median position error: 1.3651 meters

### 5. Incremental Mapping Evaluation
A separate incremental mapping experiment evaluated
19 camera poses corresponding to frames 2–20.

Sim(3)-aligned ATE RMSE: 0.3915 meters
Saved 3D landmarks: 4,798

These results cover a shorter trajectory than the
100-pose visual odometry experiment and are not directly
comparable as a measure of algorithm improvement.

### 6. PnP Localization
Persistent 3D landmarks: 269
PnP inliers: 249
Inlier ratio: 92.6%
Reprojection RMSE: 1.654 pixels
Test result: PASS

### 7. Incremental Map Expansion
Initial landmarks: 269
New landmarks: 100
Final landmarks: 369
New frame observations: 100
Test result: PASS

The expansion test uses synthetic camera observations.

### 8. Local Bundle Adjustment
Optimization window: frames 18, 19, 20
Optimized landmarks: 120
2D observations: 360
Optimization variables: 369

Initial reprojection RMSE: 1.3755 pixels
Final reprojection RMSE: 0.60655 pixels
Error reduction: approximately 55.9%

The optimizer reached its maximum of 400 function
evaluations. The optimized parameters remained finite,
and the reprojection error decreased, but strict
numerical convergence was not established.

### 9. Limitations
The custom implementation does not include verified
loop-closure detection or global pose-graph optimization.

The experiments evaluate limited portions of KITTI
Sequence 00 rather than the entire dataset.

Monocular visual odometry has scale ambiguity;
reported trajectory errors use Sim(3) alignment.

Therefore, this implementation is described as an
incremental visual odometry and mapping system,
not a complete loop-closing visual SLAM system.

### 10. Conclusion
The implementation demonstrates the core geometric
building blocks of visual localization and mapping.

Experiments verify camera pose estimation, landmark
triangulation, incremental map expansion, and local
reprojection-error reduction through bundle adjustment.
