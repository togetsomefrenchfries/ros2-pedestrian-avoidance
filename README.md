# Dynamic obstacle avoidance with Nav2 DWB

## Quick start

This repository contains the complete simulation project. Clone it separately
from 6911 workspace. On Ubuntu 24.04 with ROS 2 Jazzy installed under
`/opt/ros/jazzy`, run these commands from a terminal with GitHub access.

```bash
cd ~
git clone https://github.com/togetsomefrenchfries/ros2-pedestrian-avoidance.git
cd ros2-pedestrian-avoidance
bash project.sh check
bash project.sh demo --gui
```

The first run builds the project inside this directory and loads the ROS
environment automatically. You can leave your course workspace and `.bashrc`
unchanged. Omit `--gui` to run without a display. The robot starts moving at
15.3 seconds of simulation time by default. See the [aisle experiment report](AISLE_EXPERIMENT.md)
for a comparison of the controller configurations.

| Command from the repository root | Purpose |
| --- | --- |
| `bash project.sh check` | Check dependencies without installing packages or building |
| `bash project.sh test` | Build the project and run the Python and C++ tests |
| `bash project.sh direct --hybrid --kf --record --seed 7 --start-at 12 --bond-timeout 15` | Run the [12-obstacle hybrid experiment](results/hybrid12/) with IMM, staged speed suggestions, DWB and emergency supervision |
| `bash project.sh replay runs/RUN_NAME` | Generate a standalone HTML replay from a recorded run |
| `bash project.sh direct --kf` | Open the straight 12-obstacle trial with IMU heading and live Kalman predictions in Gazebo |
| `bash project.sh direct --no-kf` | Run the same trial with the overlay initially hidden (default) |
| `bash project.sh demo` | Run the improved 12-obstacle aisle trial headlessly |
| `bash project.sh straight --gui` | Drive straight through 6–8 obstacles: two spawning belts, two sinusoidal lanes, a 45-degree arc and stop-and-go |
| `bash project.sh baseline --gui` | Run the original predictive aisle configuration |
| `bash project.sh crossing --with-fixed --case stop` | Compare reactive, fixed and predictive DWB in the stop scenario |

See [mixed scenario and Mahalanobis association](MIXED_SCENARIO.md) for motion
parameters, obstacle speeds below 0.45 m/s, and the statistical association gate.

The launcher uses system Python and the installed Jazzy packages in its own
process. It ignores inherited course overlays and builds only `nav2/crowd_dwb`.
The root `COLCON_IGNORE` prevents a parent workspace from discovering the nested
package. Build results stay in `nav2/{build,install,log}`, experiment output in
`runs/`. Both are ignored by Git. After `git pull`, run the same command again.

If a machine is missing packages, `check` lists an apt command for review.
Installing missing packages requires system permission. The launcher never
runs sudo or edits shell configuration. Ubuntu 22.04 with Humble is untested.
Run the GUI in a desktop session or WSLg. If rendering fails, try
`LIBGL_ALWAYS_SOFTWARE=1 bash project.sh demo --gui`. For simultaneous trials
use an unused ROS domain, e.g. `bash project.sh demo --domain 89`.

The commands below are the lower-level workflow for development. Start each
terminal in this repository's root directory.

## Overview

The TurtleBot3 Burger follows a 15 m goal in a Gazebo room with twelve seeded moving obstacles with peak speeds drawn from 0.25 to 1.50 m/s. The Python tracker clusters 2D LiDAR and uses wheel odometry and timestamped transforms to estimate each landmark's position, velocity, and covariance. A track requires two consistent corrections with a speed lower bound above 0.10 m/s before it is published as moving. Four observations without credible motion clear that label. Confirmed moving tracks can coast for two seconds between observations. The simulator contact monitor records a landmark collision and reloads the same seed. Contact data is reserved for that reset and outcome recording.

## Build

Use Ubuntu 24.04 with ROS 2 Jazzy, Gazebo Harmonic, TurtleBot3 Gazebo, ros_gz, Nav2 Controller Server, DWB, Nav2 Lifecycle Manager, colcon, NumPy, and SciPy. The custom C++ critic and ROS interfaces build with the installed Jazzy toolchain.

```bash
bash build_nav2.sh
```

The build, install overlay, and colcon logs stay under `nav2/`.

## Run

In Ubuntu terminal 1:

```bash
ROS_DOMAIN_ID=73 LIBGL_ALWAYS_SOFTWARE=1 bash launch_environment.sh 7
```

The world starts moving while the TurtleBot stays parked. Use `7 false` in place of `7` for headless Gazebo.

In Ubuntu terminal 2:

```bash
source /opt/ros/jazzy/setup.bash
source nav2/install/local_setup.bash
ROS_DOMAIN_ID=73 python3 planner.py --mode predictive --route aisle
```

Use `--mode reactive` for ordinary DWB with the LiDAR obstacle costmap. Both controllers cruise at up to 0.22 m/s. The direct predictive route can reserve a faster staged crossing. Use `--route direct` to test navigation through the central crossing area. Clustering defaults to a range-aware breakpoint inspired by DATMO. Pass `--clustering fixed` to reproduce the original 0.15 m breakpoint and keep the other settings identical. Each trial records its clustering mode in `settings.txt`. The default aisle reference uses fixed waypoints based on the room layout and ends at the same 15 m goal. DWB chooses steering and speed under current sensor conditions. The reference path and local costmap use the wheel-odometry frame. For matched trials, restart the same seed and match the simulation time at which the planner starts. Keep the route fixed when comparing controller modes.

## Reproduce the 12-obstacle aisle experiment

See the [aisle experiment report](AISLE_EXPERIMENT.md) for trial results and failure analysis.

The following commands run one fresh Gazebo world each, with seed 7, a scheduled
15.3 s simulation start, the existing aisle path and the Predictive controller.
Rebuild after updating the C++ critic. Use an unused ROS domain. The default
is 87. Add `--gui` to watch or `--domain 92` to change domains.

```bash
bash build_nav2.sh
bash run_aisle.sh
bash run_aisle.sh --corrected
bash run_aisle.sh --corrected --align
bash run_aisle.sh --corrected --align --filter-walls
bash run_aisle.sh --corrected --align --filter-walls --map-boxes
bash run_aisle.sh --corrected --align --filter-walls --map-boxes --local-goal
```

Each option is off by default. The two map options assume the known crowd room
and a robot starting at the origin, facing +X. The runner requires `--corrected`
with these options because wheel-only heading drift can misregister the map.

| Option | Change |
| --- | --- |
| `--corrected` | Pair wheel odometry and Burger IMU orientation within 12 ms. Integrate signed wheel displacement along the IMU heading. Publish a consistent corrected odometry pose and TF. Preserve wheel twist and the original speed limits. |
| `--align` | Add Nav2 GoalAlign to Predictive with a 0.32 m forward point and weight 36. It discourages turning away from the local goal but can cut corners. |
| `--filter-walls` | Exclude a cluster from dynamic tracking only if every point is within 0.10 m of one known wall. The raw scan still goes to the costmap. Objects flush with a wall may be missed by the tracker. |
| `--map-boxes` | Check each sampled robot center against the two known rotated floor-plan boxes, allowing for the costmap robot radius. Penalize gaps below 0.16 m and reject forward trajectories below 0.04 m. |
| `--local-goal` | Set DWB prune distance to 0.65 m and forward prune distance to 0.85 m so the local goal tends to stay on the approaching bend. The trajectory and pedestrian prediction horizons remain at 2 s. |
| `--sensors realistic` | Replace the noiseless Gazebo IMU orientation with a consumer MEMS gyro model ([imu_device.py](simulation/imu_device.py)): 0.1 °/s white noise, a turn-on bias calibrated out at rest between 1 and 6 s, a 0.03 °/s Gauss-Markov bias drift with τ = 300 s, and a 1 % scale error. The published yaw is the integrated gyro. The DiffDrive odometry also assumes 0.0333 m wheels 0.157 m apart while the model has 0.033 m and 0.160 m. All values are in [sensor_profile.py](simulation/sensor_profile.py) and are saved to `sensors.json`. `--sensor-seed` (default `--seed`) fixes the IMU error sequence. LiDAR is unchanged. |
| `--ekf-model` | With `--ekf` only. `fixed` (default) treats IMU yaw as an absolute measurement with σ 0.1°. `growing` keeps that measurement but lets its variance grow with elapsed time (0.03 °/s bias drift) and total turn (1 % scale error). `gyro` uses IMU yaw only through its increments and carries gyro bias and scale states, so heading uncertainty is never reset. See [pose_ekf.py](dynamic_avoidance/pose_ekf.py). No model adds an absolute position or heading observation. |

The runner uses the Gazebo Harmonic Python transport bindings, PyYAML and ROS
message_filters. It saves the effective controller YAML, arguments, bag, trial
CSVs, outcome, and `metrics.json` under a new `runs/aisle-*` directory. A Gazebo
observer writes `truth.csv` only for offline scoring. It publishes nothing to ROS.
Reported position errors compare the pose available at each planner tick with
interpolated Gazebo poses and include sensor latency. Goal success is Nav2's
decision. Check `true_goal_distance_m` against the 0.18 m goal tolerance too.
The IMU provides a simulated absolute orientation. This does not model real
IMU drift. The runner does not enable reverse driving.

Completed simulations can include a collision, no progress, or a timeout.
Use the recorded outcome to classify runs. A zero runner exit code indicates
that the experiment completed and wrote metrics.

Use `--seed` and `--start` to vary encounters. Repeat each condition because ROS
timing and simulated sensor noise can change the outcome. For an offline plot
pass two completed run directories to `python3 -m evaluation.plot_aisle` in
baseline then variant order. The script uses Matplotlib and writes
`comparison.png` in the second directory. Pale lines show the nominal obstacle
sweeps. The error plot uses the common time interval. Only compare uncertainty
settings after fixing the same pose estimator, path and scoring in both arms.

## Reproduce the controlled crossing

```bash
bash build_nav2.sh
bash run_crossing.sh --seed 7
```

This runs ordinary DWB and predictive DWB in separate fresh copies of the same one-cylinder fixture on an isolated ROS domain. Both use the same path, adaptive clustering, 0.22 m/s cap, and scheduled 8.0 s simulation start. The cylinder makes one transverse sweep. The local reference goal is 3.4 m down the room. The pair directory contains the controller configuration, generated worlds, console logs, each run's CSVs and result JSON, and a ROS bag with raw LiDAR, clock, transforms, wheel odometry, track messages, reference path, velocity commands, and collision notifications. The pair's `comparison.json` records both actual start times and validates their match. The runner is headless by default. To watch the trials, use `bash run_crossing.sh --seed 7 --gui`. Gazebo opens a fresh window for each trial and closes it when that trial ends. The TurtleBot starts following the path at simulation time 8.0 s.

Use the case flag to vary the arrival timing while the robot still starts at 8.0 s:

| Case | Cylinder starts | Fixture |
| --- | ---: | --- |
| `early` | 9.5 s | Cylinder reaches the center before the robot |
| `matched` | 12.0 s | Cylinder and robot approach the center at about the same time |
| `late` | 16.0 s | Cylinder reaches the center after the robot's normal arrival |
| `occluded` | 12.0 s | Matched timing with a blue screen beside the route |
| `stop` | 12.0 s | Same approach as matched, with a 3 s hold near the centerline before continuing |

### Stop-and-resume comparison

```bash
bash run_crossing.sh --case stop --with-fixed --seed 7 --domain 186
```

Append `--gui` to watch. The position command moves at 0.45 m/s from y = 1.45 m,
holds at y = 0.10 m from simulation time 15 to 18 s, then continues to y = −1.45 m.
The simulated joint can lag behind the command. The tracker and controller receive
no stop schedule. Use `--case matched` with the same flags for the uninterrupted sweep.
The single-cylinder schedule is deterministic and does not vary with the seed.

By default the runner compares Reactive and Predictive. On any crossing case,
`--with-fixed` inserts FixedPredictive between them. All three use the same path,
start time, adaptive LiDAR clustering and 0.22 m/s cap. FixedPredictive keeps
the Kalman filter, time-aligned overlap checks and 0.30 m soft gap target.
Only the critic's uncertainty multiplier changes from 1.0 to 0.0. This affects
both the near-term rejection margin and the soft distance penalty.
The planner flag `--mode fixed` is independent of `--clustering fixed`.

Each trio writes `runs/crossing-trio-*/comparison.json`. Check `matched_start`
and each outcome before comparing times. In each mode's `motion` object,
`low_speed_s` sums logged intervals with absolute odometry speed below 0.02 m/s,
including startup and turning. `min_lidar_m` is the nearest scan return measured
from the robot base, including static geometry. It does not measure true surface
clearance. A collision ends a run early. Compare travel times among successful runs.

To test the stopped-track change, repeat with the option below. Leave it off to
reproduce the original moving-only selection in the crossing experiment.

```bash
bash run_crossing.sh --case stop --with-fixed --retain-stopped --seed 7 --domain 186
```

With `--retain-stopped`, a track previously confirmed as moving stays in
`/crowd/tracks` while the tracker maintains it, even when its motion label clears.
It keeps the current Kalman state and expires normally after missing observations.
Never-confirmed static tracks stay excluded. The `moving_tracks` CSV column still
counts motion labels. The reactive controller ignores the track stream. The staged
direct route already retained former movers and keeps its existing behavior.

For a speed plot, install Matplotlib if needed and pass the two output directories
in order, replacing the example names with the printed folders.

```bash
python3 evaluation/plot_stop.py runs/crossing-trio-ORIGINAL runs/crossing-trio-RETAINED
```

The plot is saved as `stop-comparison.png` in the second folder.

For example, `bash run_crossing.sh --case occluded --gui` shows the occluded pair. Compare the two controllers within each case. The case and cylinder start time are saved in `comparison.json`.

## Verified crossing result

Two independent seed-7 pairs both started at Gazebo time 8.0 s. At the shared 0.22 m/s cap, ordinary DWB contacted the cylinder after 7.17–7.18 s and about 1.45 m of odometry travel. Predictive DWB waited for the cylinder and reached the 3.4 m goal within its 0.18 m tolerance after 19.55–19.61 s. Both repetitions saved sensor bags. This result is specific to the controlled crossing and does not establish performance in the 15 m crowd arena.

### Stress checks with the revised motion label

All five matched seed-7 pairs below used the shared 0.22 m/s cap and saved both sensor bags. Predictive DWB reached the 3.4 m goal in each pair.

| Case | Ordinary DWB | Predictive DWB |
| --- | --- | --- |
| Early | Goal, 16.0 s | Goal, 18.7 s |
| Matched | Cylinder contact, 7.2 s | Goal, 19.0 s |
| Late | Goal, 16.0 s | Goal, 18.3 s |
| Occluded, first rerun | Cylinder contact, 7.2 s | Goal, 18.0 s |
| Occluded, repeat | Cylinder contact, 7.2 s | Goal, 18.1 s |

The earlier screened attempt stalled before the goal after publishing moving tracks for stationary geometry. The revised track label requires repeated motion evidence and clears after repeated quiet observations. Confirmed moving tracks still coast through brief gaps. The 15 m crowd trial has yet to be verified with this tracker revision.

## Architecture

| Component | Role |
| --- | --- |
| `simulation/` | Gazebo arena, moving obstacle commands, contact reset, and environment launch |
| `dynamic_avoidance/tracking.py` | LiDAR clustering, Mahalanobis-gated association, Kalman tracking, retained velocity through brief occlusion |
| `dynamic_avoidance/imm.py` | Circle-fit LiDAR centres and three-mode IMM tracks for the `layered` controller |
| `dynamic_avoidance/supervisor.py` | Safety supervisor between Nav2 and the robot for the `layered` controller |
| `dynamic_avoidance/trial.py` | Publishes typed track estimates, sends a Nav2 FollowPath goal, and records sensor logs |
| `nav2/controller.yaml` | Configures Nav2 Controller Server, standard DWB critics, local costmap, and forward-only velocity sampling |
| `nav2/crowd_dwb` | Custom DWB critic and ROS track interfaces |
| `evaluation/summarize.py` | Summarizes measured trial outcomes and motion |

DWB selects local trajectories. The custom critic compares each candidate pose with the track prediction at the matching time. It rejects imminent footprint overlap and penalizes shortfalls from the 0.30 m desired gap, with a term for forecast uncertainty. The 0.30 m value is a soft preference in the predictive critic; near-term inferred footprint overlap is a rejection. The configured forward minimum is zero. Reverse is excluded, except in the `Layered` controller (see [Layered avoidance](#layered-avoidance-on-the-mixed-motion-route)). The separate Python trajectory sampler and stop-line controller have been retired.

## Staged direct-route navigation

Run `bash project.sh direct --kf` to see the full 15 m route from above.
Type `k` and press Enter in the launching terminal to toggle the overlay during
the run. Tracking and navigation continue in both modes. Green dots show the
current estimates from `/crowd/tracks`, blue dots show the one-second predictions,
and pink dots show the two-second predictions. Each ellipse encloses 90% of the
predicted Gaussian position distribution. Its size describes position uncertainty
and excludes the physical obstacle radius. Only tracks sent to the planner appear.

This launcher waits for Nav2 to activate. It records the controller configuration,
logs, planner data and independent Gazebo poses in `runs/direct-imu-*/`.
On slower WSLg systems, `bash project.sh direct --kf --bond-timeout 15` gives
the lifecycle manager 15 seconds to receive a heartbeat for this run only.

Use `python3 planner.py --mode predictive --route direct` for staged crossings. The reference runs along increasing odometry x. The ordinary DWB baseline, aisle route, and controlled crossing fixture retain their established navigation behavior.

The terminal prints confirmed `IN FRONT`, `IN LINE`, and `PASSED` transitions. The labels use a signed longitudinal offset and Gaussian probability calculated from the Kalman position covariance, conditional on wheel odometry. The in-line band includes the robot and obstacle footprints. A state transition requires at least 90% probability. Missing observations preserve the last declaration. When the robot reaches a checked gap after passing, the stage changes to `IN FRONT` for the next confirmed track, or reports that it is awaiting a new landmark if none is available.

The sequencer estimates each nearby sweep from its recent LiDAR centroid history and motion. A bounded time-aligned rollout checks passage through the active sweep and whether the robot could brake before the next sweep. It considers every retained moving track, including the one the robot just passed. The DWB critic enforces a braking limit before the active sweep until a crossing window opens. After the robot reaches alignment, the critic applies the next sweep’s braking boundary if it lies beyond the active sweep and there is still room to brake. The live DWB obstacle and forecast checks also apply. The direct controller keeps its heading near +x while waiting and crossing. During approach, a newly measured nearer sweep can take priority if the active crossing has not begun and the planner can still brake for the new sweep. This staged policy targets adjacent crossings and depends on credible observations and a gap that fits the robot.

The trial CSV adds the last confirmed state and its confidence, active and next track IDs, estimated gap, staging limit, and reason. Rebuild with `bash build_nav2.sh` before restarting the environment after a message schema change.

## Time-to-conflict check

DWB generates robot trajectories from wheel odometry and configured acceleration limits. The new critic uses zero robot covariance and propagates each LiDAR track's Kalman position and velocity covariance to each trajectory time. Instead of checking only pose samples, it finds the minimum relative separation between consecutive samples. A forward candidate is rejected if its nominal footprints overlap anywhere in the two-second horizon. The near-term check also rejects predicted overlap after adding a bounded landmark uncertainty allowance. Every track participates in the rejection check. Euclidean distance to the closest track ahead picks the track shown in diagnostics.

The in-line time is the predicted time when the closest forward track and robot have the same longitudinal projection. The lateral distance at that time is reported separately. In-line status alone does not imply contact. The three 90% staging labels and the braking limit remain separate from this trajectory check.

`dynamics.csv` records the commands accepted by DWB with their closest forward track, predicted in-line time and lateral separation, minimum nominal footprint gap across tracks, and the number of candidates rejected by the collision checks in that cycle. The timestamps are in simulation time. Times that do not occur within the sampled forecast are blank or NaN. Rejected-only cycles can be investigated in the DWB rejection diagnostics in the environment log.

## Results and graphs

`Planner output` points to two CSVs inside `runs/`:

- `trial.csv` records timestamps, odometry pose and velocity, DWB commands, nearest LiDAR return, visible and occluded moving-track counts, distance to goal, and outcome.
- `tracks.csv` records track ID, last observation time, position, velocity, position covariance, and velocity covariance at each forecast lead from zero to four seconds. Use the same track ID and forecast lead when plotting a time series.

Report goal completion, time to goal, distance driven, low-speed time, minimum LiDAR return, and simulated landmark contacts over matched trials. The nearest LiDAR return is measured from the robot base and includes static obstacles. Estimate forecast agreement against later matched observations if desired and report the fraction of forecasts with a match. Earlier standalone runs are retained with their original CSV formats.

```bash
python3 evaluation/summarize.py runs/dwb-*/trial.csv
```

The staged controller checks the cruise-speed rollout on approach. If it reaches the braking boundary without a reservation, it waits until wheel odometry indicates it has stopped, then tests 0.22, 0.30, 0.38, and 0.45 m/s in order. Each rollout includes acceleration through the active sweep and checks whether there is room to brake beyond it. The robot can keep moving through alignment, and the CSV records the prior landmark’s relative position while its LiDAR track is retained. DWB prefers the selected speed subject to its live LiDAR and trajectory checks. Each scan revalidates the reserved speed and checks other available speeds if it becomes infeasible. The trial CSV records the checks and indicates when DWB reports holding for collision risk. The terminal reports each crossing reservation and the confidence-based progress transitions.

## Layered avoidance on the mixed-motion route

The `layered` controller is built for obstacles that do not just sweep back and
forth. It has three layers:

1. **Prediction** (`dynamic_avoidance/imm.py`). Each LiDAR cluster is fitted with a
   circle of the pedestrian radius, because the mean of the returns sits about
   0.4 r in front of the true centre. Each track runs a three-mode IMM
   (stationary, uniform, maneuver), so its forecast spread grows faster when it is
   not moving steadily.
2. **Planner** (`Layered` in `nav2/controller.yaml`). DWB with the reference path as
   a soft preference (PathDist 8, PathAlign 6, against 26 and 18 in `Predictive`),
   slow reversing down to −0.10 m/s at a cost, and a hard bounded-acceleration
   check for the first second of every forecast. Forecasts are clipped to the floor.
3. **Supervisor** (`dynamic_avoidance/supervisor.py`). It sits between Nav2 and the
   robot. If the planner's command, stopping included, is forecast to touch an
   obstacle within 1.5 s, it takes over with whichever of brake, full forward or
   full reverse (straight or turning) keeps the largest forecast gap.

```bash
bash run_straight.sh --controller layered --start 6 [--gui]
bash run_straight.sh --controller predictive --start 6
python3 -m evaluation.mixed_report runs/straight-*/
```

`mixed6` motion is deterministic, so a pair of runs with the same `--start` meets the
obstacles in the same state. Paired results so far (13 December 2026; the 40 s pair
was still running). Gap is the smallest true footprint gap from Gazebo, with a
round-robot radius of 0.105 m:

| Start (s) | Predictive | Layered | Layered reversing | Supervisor takeovers |
| --- | --- | --- | --- | --- |
| 6 | collision at 38.2 s (gap 0.02 m) | goal in 78.4 s (gap 0.18 m) | 1.6 s | 1 |
| 12 | collision at 7.5 s (gap 0.02 m) | goal in 87.3 s (gap 0.22 m) | 1.8 s | 1 |
| 15.3 | goal in 84.7 s (gap 0.31 m) | goal in 84.0 s (gap 0.28 m) | 0.6 s | 1 |
| 22 | goal in 78.1 s (gap 0.30 m) | goal in 77.3 s (gap 0.21 m) | 0 s | 0 |
| 30 | collision at 28.6 s (gap 0.03 m) | goal in 84.8 s (gap 0.16 m) | 1.9 s | 5 |

Layered reached the goal in all 5 pairs, while Predictive collided in 3 of them, with
similar travel times. It almost never left the centreline (at most 0.15 m). The
collisions were avoided by waiting and by the supervisor's short reverse escapes,
not by detours. The IMM labels paused stop-and-go obstacles as stationary (81 %) and
belts as uniform (91 %), but it also labels most reversals and arcs as uniform.
See [MIXED_SCENARIO.md](MIXED_SCENARIO.md) for the lane definitions.

## Replay finished trials without Gazebo

`evaluation/replay.py` rebuilds a finished run from its logs as a self-contained HTML
page. Open it in any browser. Generating a folder of 25 runs takes about 6 s. Source
ROS 2 first so the LiDAR returns can be read from the bag. Without ROS the page is
still written, but without that layer.

```bash
source /opt/ros/jazzy/setup.bash
source nav2/install/local_setup.bash
python3 -m evaluation.replay runs/direct-sweep
python3 -m evaluation.replay runs/aisle-wheel-1gni4dcc --no-scan
```

A run folder gets `replay.html`. A folder of runs gets one page per finished run (runs
without `metrics.json` are skipped) and a sortable `replay_index.html` with the
outcome, time, minimum true clearance and minimum LiDAR return of each run. Under WSL,
open a page in the Windows browser with
`explorer.exe "$(wslpath -w runs/direct-sweep/replay_index.html)"`.

The map shows:
- the Gazebo robot pose (solid) and the `/odom` pose the planner used (dashed);
- true obstacle poses from `obstacles.csv`, or from `obstacle_truth.csv` for `mixed6`
  runs, where belt cylinders appear only while they exist and each lane is drawn along
  the path its obstacles took. Older runs without either file use the seeded command
  schedule, which ignores joint lag;
- LiDAR tracks with 2σ ellipses and +1 s and +2 s forecasts;
- raw LiDAR returns placed with the believed pose, so heading drift shows up as rotated
  walls;
- the reference path and the staging stop line.

The side panel lists true clearance, localization error, speed and command, and planner
state. The timeline plots true clearance and speed; click or drag it to seek. Keys:
space plays or pauses, ←/→ moves 1 s, and Shift+←/→ moves 0.1 s. Scroll to zoom and
drag to pan. **Jump to closest approach** moves to the smallest true clearance.
Append `#t=51.2` (seconds after the navigation start) or `#closest` to the page URL to
open at a given moment. Clearance is the centre distance minus the obstacle radius and
a 0.105 m robot radius. The Burger is not round, so small negative values can occur
without a contact report.
