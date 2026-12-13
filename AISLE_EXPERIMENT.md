# Aisle experiment with 12 moving obstacles

## Reproduce the trials

Run the following commands one at a time from the repository root in an Ubuntu
terminal. The launcher checks dependencies and builds the project locally.

```bash
bash project.sh baseline --gui
bash project.sh demo --gui
```

Each command starts a fresh Gazebo world and closes it when the trial ends.
Omit `--gui` to reproduce the headless runs reported here. The defaults are
seed 7, a navigation start at 15.3 seconds of simulation time, and ROS domain
87. Each trial creates a separate directory under `runs/`. A successful process
exit means the runner recorded the trial. Check `outcome` in `metrics.json` to
see whether the robot reached the goal.

## Why the original controller collided

Both baseline runs ended in contact. In the second run, the robot hit obstacle
4 about 37.69 seconds after navigation began. At the last planner sample,
wheel odometry placed the robot at (4.26, −3.21) m. Interpolating Gazebo poses
at the same timestamp placed it at (5.10, −1.62) m, about 1.80 m away. The
robot had drifted into the area swept by the moving obstacles.

These coordinates come from the reproduction run. The earlier incident log
had no independent pose recording, so the exact position in that incident
remains unknown.

## Trial results

All runs used Predictive DWB, the same aisle waypoints, and a forward speed
range of 0 to 0.22 m/s. After the two baseline runs, each row builds on the
previous configuration. Elapsed time starts when navigation begins. For
unsuccessful runs, it measures time to collision or termination.

| Configuration | Outcome | Elapsed time (simulated s) | Record |
| --- | --- | ---: | --- |
| Baseline 1 | Hit obstacle 6. Bag recording stopped early, but the independent CSV was complete. | 58.15 | [Metrics](docs/examples/aisle-wheel-67ffo07y/metrics.json) |
| Baseline 2 | Hit obstacle 4 | 37.69 | [Metrics](docs/examples/aisle-wheel-kzzk9s3r/metrics.json) |
| Add IMU heading correction | Turned around, retraced the route, and timed out | 170.00 | [Metrics](docs/examples/aisle-imu-t_dks41f/metrics.json) |
| Add GoalAlign | Hit the low block | 59.84 | [Metrics](docs/examples/aisle-imu-align-2n_a24sn/metrics.json) |
| Filter wall returns | Hit the low block | 59.09 | [Metrics](docs/examples/aisle-imu-align-walls-ae40dc8g/metrics.json) |
| Check mapped boxes | Stopped before the block. Nav2 reported no progress. | 94.77 | [Metrics](docs/examples/aisle-imu-align-walls-map-674gcf4s/metrics.json) |
| Shorten only the forward pruning distance | Pruning left an empty path. Nav2 aborted the run. | 4.57 | [Metrics](docs/examples/aisle-imu-align-walls-map-local-0r7emy0t/metrics.json) |
| Set the pruning distance to 0.65 m and the forward pruning distance to 0.85 m | Reached the goal with no recorded contact | 105.13 | [Metrics](docs/examples/aisle-imu-align-walls-map-local-k64ltit3/metrics.json) |

In the final run, the robot finished 0.169 m from the goal, within the 0.18 m
tolerance. The minimum sampled distance from the robot's center to the edge of
the low block was 0.314 m. Odometry reported speeds below 0.02 m/s for a total
of 11.1 seconds, including turns, starts, and stops. The ROS bags for baseline
2 and the final run both passed SQLite integrity checks.

![The dashed gray line shows the baseline odometry estimate. Red and green show the actual baseline and final paths. Pale gray lines show the obstacle sweeps.](docs/examples/aisle-imu-align-walls-map-local-k64ltit3/comparison.png)

## Matched comparisons

We compared the first 37.6 seconds of baseline 2 and the final run by
interpolating Gazebo poses at each planner timestamp. Position root mean
square error fell from 1.149 m to 0.013 m. Mean absolute heading error fell
from 19.35° to 0.12°. At 37.6 seconds, the robot in the final run was at
(5.36, −3.03) m. These simulation measurements include message latency.

We also counted moving tracks observed within 7 cm of the south wall through
simulation time 52.9 s. We counted only zero-horizon records with a detection
in the current scan. The GoalAlign run had 142 such records, and the run with
wall filtering had none. A single object can appear in multiple records. Both
runs later ended in contact with the low block.

## Implementation

1. [Heading correction](dynamic_avoidance/heading_odom.py) pairs IMU and wheel
   odometry measurements by timestamp. The [wheel travel integrator](dynamic_avoidance/wheel_travel.py)
   accumulates signed wheel displacement along the IMU heading. Navigation and
   LiDAR tracking share the same transforms. Gazebo poses are reserved for
   offline evaluation. The simulated IMU supplies absolute orientation, so
   performance on physical hardware requires separate validation.
2. The [experiment runner](evaluation/aisle.py) copies the DWB configuration
   and adds Nav2's GoalAlign critic to penalize headings that point away from
   the local goal. The robot can turn around and drive forward along its
   previous route even though reverse commands are disabled. Path pruning
   controls how much of the reference path DWB sees. The pedestrian prediction
   horizon remains two seconds.
3. [Wall filtering](dynamic_avoidance/tracking.py) excludes a cluster from
   dynamic tracking only when every point is close to the same known wall.
   The costmap still receives the raw scan. The tracker may miss objects
   immediately alongside a wall.
4. The [predictive critic](nav2/crowd_dwb/src/predictive_critic.cpp) samples
   each candidate trajectory and computes the [distance to each rotated box](nav2/crowd_dwb/src/prediction.hpp).
   After subtracting the robot radius, the critic penalizes gaps below 16 cm
   and rejects forward trajectories with gaps below 4 cm. A unit test checks
   the mapped box dimensions against the simulation world.

## Limitations and next steps

Results can vary even with the same seed and start time. We ran each modified
configuration once. These trials cannot establish collision rates or show
whether covariance-aware prediction reduces waiting.

For the next comparison, keep localization, local planning, and map settings
consistent across the reactive, fixed, and predictive controllers. Vary the
seed and start time. Report goal completion, collisions, time at low speed,
and minimum ground-truth pedestrian clearance separately. The closest LiDAR
return can come from a wall or box.
