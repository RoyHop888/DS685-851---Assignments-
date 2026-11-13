# StellaVSLAM + Nav2 Autonomous Navigation Test

## Localization configuration
- StellaVSLAM localization bridge: enabled
- StellaVSLAM map-to-odom TF broadcast: enabled
- AMCL map-to-odom TF broadcast: disabled
- Nav2 navigation server: active

## Navigation goal
- Frame: map
- Target X: 1.03 m
- Target Y: 0.60 m
- Target orientation: identity quaternion

## Navigation result
- Goal accepted: yes
- Action status: SUCCEEDED
- Error code: 0

## Gazebo odometry
Before:
- X: 0.5500456102214988 m
- Y: -0.0304383474086051 m

After:
- X: 0.7343517493198457 m
- Y: -0.19479618724239403 m

Displacement: approximately 0.247 m.

## Conclusion
Nav2 successfully completed an autonomous navigation goal while
StellaVSLAM supplied the map-to-odom localization transform.

The robot's physical movement was independently confirmed using
Gazebo odometry. This demonstrates functional StellaVSLAM-to-Nav2
integration in simulation.

Limitations:
- Initial map alignment was calibrated against an AMCL reference pose.
- Navigation success does not establish long-term localization accuracy.
- The test was conducted in simulation.
