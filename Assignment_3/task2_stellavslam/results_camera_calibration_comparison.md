# Camera Calibration and StellaVSLAM Comparison

## Camera and Video
- Camera: Samsung Galaxy S24 rear 1x camera
- Video resolution: 848 x 478
- Calibration target: 9 x 6 internal checkerboard corners
- Selected calibration images: 10
- RMS reprojection error: 0.20217 pixels
- Even/odd focal-length difference: 1.492%

## Original Estimated Calibration
- fx = 650.0
- fy = 650.0
- cx = 424.0
- cy = 239.0
- Distortion assumed zero

## Measured Video Calibration
- fx = 1125.559017
- fy = 1128.269653
- cx = 410.623758
- cy = 220.378973
- Distortion = [-0.05970048396267949, 0.0, -0.0014247344630267088, 0.004886571442919364, 0.0]

## StellaVSLAM Results
### Original estimated configuration
- 747 saved 3D landmarks
- 31 saved keyframes
- Partial successful reconstruction

### Measured calibration configuration
- Initialization succeeded multiple times
- Tracking was repeatedly lost after initialization
- System resets cleared the temporary maps
- Final saved map: 0 landmarks and 0 keyframes

## Interpretation
The measured camera model achieved a low checkerboard reprojection
error and improved even/odd calibration consistency. However, it did
not improve StellaVSLAM tracking on the existing indoor recording.

The original estimated configuration produced the stronger saved
reconstruction and is retained as the baseline result.

The reason for the tracking difference remains unverified.
Possible factors include camera-model sensitivity, video stabilization,
crop differences, and limited visual parallax.

## Limitations
- Monocular reconstruction has arbitrary scale.
- The original camera parameters were estimated, not calibrated.
- The measured calibration has not been independently validated.
- The recording used a smartphone rather than the specified UVC camera.
- Tracking was incomplete in the successful baseline run.
