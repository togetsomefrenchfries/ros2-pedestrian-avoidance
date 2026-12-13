# Change log

This file is the shared record of what each of us changed and which features were added.
Keep entries short. Detailed usage belongs in each feature's own documentation: the
README section, the module docstring (`python3 -m <module> --help`), or a dedicated
report such as [EKF_COMPARISON.md](EKF_COMPARISON.md). Link to it from the entry.

## How to add an entry

1. Add your entry at the top of **Unreleased**, newest first.
2. Use this template:

   ```markdown
   ### YYYY-MM-DD — Short title (author or session)
   - **What:** one or two sentences on the change or the new feature.
   - **Files:** `path/one.py` (new), `path/two.py` (changed).
   - **Usage:** where the instructions live (README section, docstring, report).
   - **Notes:** behaviour changes, defaults that moved, known limits. Omit if none.
   ```

3. Say whether a change alters the default behaviour of an existing command.
   Readers need this before comparing new results with old ones.
4. When the work is committed, move its entries under a heading with the commit
   hash, for example `## b118a3d..abc1234`.

## Unreleased

Everything below is new since `b118a3d` (Fix README instructions for cloning
repository). Eric's direct-route launcher is commit `c4fcf69` on GitHub `main`. The
local work is commit `5d96e75` plus the merge of `c4fcf69` into it (`16801d7`), and both
are on GitHub `main`. Default behaviour of existing commands is unchanged unless an entry says
otherwise.

### 2026-12-13 — Replay viewer reads mixed6 runs (Claude Code, side session)
- **What:** `evaluation.replay` now draws `mixed6` runs. It reads obstacle poses from
  `obstacle_truth.csv` when there is no `obstacles.csv`, and shows each belt cylinder only
  between its first and last recorded pose, since belts are spawned and removed. Lanes are
  drawn along the paths the obstacles actually took (the arc lane is curved), instead of
  the twelve tilted `crowd12` lanes. Obstacle names with a non-numeric suffix (`shm1`,
  `arc`, `stop_go`) no longer stop the page. The page title and index name the scenario,
  and `mixed6` runs are labelled by start offset rather than seed.
- **Files:** `evaluation/replay.py`, `README.md`.
- **Usage:** `python3 -m evaluation.replay runs/mixed-sweep`.
- **Notes:** Pages for crowd and aisle runs are unchanged. Obstacles outside their
  lifetime are stored as `null` in the page data and skipped when drawing and in the
  clearance trace. Lanes are now stored as polylines; two-point `crowd` lanes draw as before.
  README has a new section, [Layered avoidance on the mixed-motion route](README.md#layered-avoidance-on-the-mixed-motion-route),
  with the paired `mixed6` results so far.

### 2026-12-13 — Layered avoidance: IMM tracks, path-soft DWB, safety supervisor (Claude Code, main session)
- **What:** A new `layered` controller option in three layers, for the `mixed6` straight route.
  1. **Prediction.** LiDAR clusters are fitted with a circle of the pedestrian prior radius
     (0.19 m), not averaged. The mean of the returns sits about 0.4 r in front of the true
     centre. Tracks run a three-mode IMM: stationary, uniform (q 0.01 m²/s³) and maneuver
     (q 0.30 m²/s³). Each track publishes its probability-weighted process noise and mode
     probabilities, so the forecast covariance grows faster for obstacles that are not
     moving steadily.
  2. **Planner.** A `Layered` DWB controller. The reference path is a soft preference
     (PathDist 8, PathAlign 6, against 26/18 in Predictive), GoalDist is 24, and reversing
     down to −0.10 m/s is allowed with a cost. The predictive critic adds a hard
     bounded-acceleration check (0.4 m/s², first 1 s) that holds for any motion pattern,
     clips forecasts to the floor, and uses each track's own process noise.
     `patient_progress_checker` allows 75 s without progress.
  3. **Supervisor.** `dynamic_avoidance.supervisor` sits between Nav2 (`/cmd_vel_nav`) and
     the robot (`/cmd_vel`). If the planner's command, stopping included, is forecast to
     touch an obstacle within 1.5 s, it switches to whichever of stop, forward or reverse
     (straight or turning) keeps the largest forecast gap over 2 s, walls included. It
     holds that choice for at least 0.6 s.
- **Files:** `dynamic_avoidance/imm.py` (new), `dynamic_avoidance/supervisor.py` (new),
  `dynamic_avoidance/tracking.py`, `dynamic_avoidance/trial.py`, `nav2/crowd_dwb/msg/Track.msg`,
  `nav2/crowd_dwb/src/prediction.hpp`, `nav2/crowd_dwb/src/predictive_critic.cpp`,
  `nav2/controller.yaml`, `simulation/environment.launch.py`, `evaluation/aisle.py` (changed);
  `evaluation/mixed_report.py` (new); `tests/test_imm.py`, `tests/test_supervisor.py` (new),
  `tests/test_heading_odom.py`, `nav2/crowd_dwb/test/prediction_test.cpp` (extended).
- **Usage:** `bash run_straight.sh --controller layered [--gui]`, then
  `python3 -m evaluation.mixed_report RUN_FOLDER` for outcome, true clearance, reversing time,
  takeovers and IMM classification per obstacle kind. Rebuild with `bash build_nav2.sh`
  (the Track message changed).
- **Notes:** Defaults are unchanged. `--controller` defaults to `predictive`; the new critic
  parameters default to off; the `supervisor` launch argument defaults to false; and
  `Tracker()` still builds constant-velocity tracks. The tracks CSV gained four trailing
  columns, and the trial CSV gained a trailing `supervisor` column. On the direct route,
  a briefly stale track stream now only forbids speeding up (`hold_forward_heading` only).
  The earlier lane-memory staging fixes were withdrawn, because they only suit
  back-and-forth motion. `evaluation/compare_direct.py` remains as a before/after page for
  direct-route folders.

### 2026-12-13 — Failure diagnosis for direct-route runs (Claude Code, main session)
- **What:** An offline tool that explains how each direct run ended, using the recorded
  Gazebo truth. It names the obstacle that was actually touched (from the contact log),
  replays the staging decisions before contact, and assigns a failure mode: `reversal`
  (the obstacle turned around during a reserved crossing, and the robot then stopped in
  its path), `held` (the staging line was too close), `moving`, `near miss` or `clean`.
  At the moment the reservation is dropped, it also computes the true gap for two
  counterfactuals: full acceleration to 0.45 m/s, or braking. It scores every track
  forecast against truth: error per lead, and how often the truth falls inside the 90 %
  ellipse.
- **Files:** `evaluation/diagnose_direct.py` (new). Writes `<run>/diagnosis.json`, plus
  `diagnosis.md`, `diagnosis.csv`, `forecast_error.csv` and `diagnosis.png` in the folder.
- **Usage:** `python3 -m evaluation.diagnose_direct runs/direct-sweep [--mode predictive|reactive|all]`;
  the modes are described in the module docstring.
- **Notes:** Read-only on run data. Findings for the 13 predictive runs in
  `runs/direct-sweep` (costmap resolution 0.05 m, before the merge):
  - 7 of the 9 collisions are `reversal`. In every one of them, accelerating through at
    the moment the reservation was dropped would have left a true gap of 0.33–0.57 m.
  - The other 2 collisions are `held`. The 3 `near miss` runs failed the same way: lanes
    tilted 7–8°, and staging lines 0.20–0.27 m from the true path, where the design
    margin is at least 0.42 m.
  - Track position error at lead 0 has a median of 0.16 m (LiDAR centroid bias), and
    only 2 % of the 90 % ellipses contain the truth.
  - At 4 s the 90th-percentile error is 2.2 m, and constant-velocity forecasts run past
    the room walls.

### 2026-12-13 — Merge of GitHub `main` (`c4fcf69`) into the local work (Claude Code, side session)
- **What:** Both sides had added a new `evaluation/direct.py` with different contents.
  The local batch runner keeps the name `evaluation/direct.py`, because
  `runs/direct-sweep/run_all.sh` and `evaluation/direct_table.py` depend on it. Eric's
  interactive Gazebo launcher moved to `evaluation/direct_view.py`, and `project.sh direct`
  now calls it. `bash project.sh direct --kf` works as before.
- **Files:** `evaluation/direct_view.py` (renamed from Eric's `evaluation/direct.py`),
  `project.sh` (one line).
- **Usage:** Unchanged. See Eric's entry below.
- **Notes:** Tell anyone who runs `python3 -m evaluation.direct --kf` directly to use
  `evaluation.direct_view` instead.

### 2026-12-13 — Direct-route Gazebo launcher with live Kalman forecast overlay (userEricD, `c4fcf69`)
- **What:** `bash project.sh direct` opens the straight 12-obstacle trial in a top-down
  Gazebo view, with IMU heading. With `--kf`, or by typing `k` and Enter at run time,
  Gazebo markers show each planner track now (green), at +1 s (blue) and at +2 s (pink),
  with 90 % position contours. The launcher waits for Nav2 to activate. `--bond-timeout`
  helps on slow WSLg machines.
- **Files:** `evaluation/direct_view.py` (new, after the merge rename),
  `simulation/kf_view.py` (new), `tests/test_kf_view.py` (new), `project.sh`,
  `README.md`, `nav2/controller.yaml`.
- **Usage:** README [Staged direct-route navigation](README.md#staged-direct-route-navigation)
  and the Quick start table.
- **Notes:** **Behaviour change for every controller:** the local costmap resolution
  went from 0.05 m to 0.025 m. Runs recorded before this change, including the
  2026-12-13 direct sweep in `runs/direct-sweep/`, are not directly comparable with
  later runs.

### 2026-12-13 — Offline trial replay viewer (Claude Code, side session)
- **What:** Turns any finished run into a self-contained HTML replay with a top-down
  animated view, so results can be inspected without starting Gazebo. A folder of runs
  also gets a sortable index page. The view shows the true and believed robot pose,
  true obstacle poses, LiDAR tracks with 2σ ellipses and +1 s/+2 s forecasts, raw LiDAR
  returns, the reference path, the staging stop line, planner state, and time series of
  true clearance and speed. The page can jump to the closest approach.
- **Files:** `evaluation/replay.py` (new). Writes `<run>/replay.html` and
  `<folder>/replay_index.html`.
- **Usage:** README section [Replay finished trials without Gazebo](README.md#replay-finished-trials-without-gazebo)
  and `python3 -m evaluation.replay --help`.
- **Notes:** Read-only on run data. Aisle runs have no `obstacles.csv`, so their
  obstacles are drawn from the seeded command schedule without joint lag (the page
  says so). Clearance uses the same round-robot approximation as `evaluation.direct`
  (robot radius 0.105 m), so it can go slightly negative without a contact report.

### 2026-12-13 — Configurable crowd layouts and direct-route sweep (Claude Code, main session)
- **What:** The crowd room is now described by a `CrowdSpec`: lane count, spacing,
  speed range, amplitude, tilt and shape. Named presets: `crowd12` (the original
  12-obstacle room, still the default), and `sparse4-*` / `sparse5-*` (4 or 5
  cylinders with slow, walking, fast or mixed speeds). A new runner records one
  straight direct-route trial in any layout. It writes `obstacles.csv`, the true pose
  of every obstacle, from an independent Gazebo observer, and scores the true minimum
  clearance. A sweep script runs 6 presets × 2 controllers × 2 seeds, two trials at a
  time, and tabulates the results.
- **Files:** `simulation/scenario.py`, `simulation/world.py`,
  `simulation/environment.launch.py` (new `crowd_spec` launch argument),
  `dynamic_avoidance/trial.py` (`--start-at` now also allowed for the direct route),
  `evaluation/direct.py` (new; `--controller` takes another Nav2 YAML, copied into
  the run folder), `evaluation/direct_table.py` (new),
  `runs/direct-sweep/run_all.sh` (new), `tests/test_crowd_spec.py` (new).
- **Usage:** Docstrings of `evaluation/direct.py` and `evaluation/direct_table.py`,
  and the header of `runs/direct-sweep/run_all.sh`. There is no README section yet.
- **Notes:** The 24-trial sweep finished on 2026-12-13, plus one earlier GUI run of
  `sparse4-slow`, so 25 runs. Results are in `runs/direct-sweep/summary.csv`, and
  replays in `runs/direct-sweep/replay_index.html`. Predictive reached the goal in
  4 of 13 runs and reactive in 3 of 12. All 9 predictive collisions happened with the
  robot stopped: 3 at a staging line too close to a tilted lane, and 6 after stopping
  inside a lane when the crossing window closed.

### 2026-12-13 — Direct-route progress tie-break in the predictive critic (Claude Code, main session)
- **What:** On the direct route, when no crossing speed is reserved, the critic adds a
  small cost for driving below the speed cap. From rest, the acceleration limit lets
  DWB sample only 0.045 m/s. That is too little to change `GoalDist`, so standing still
  could win every cycle and the robot never left the start. The staging limit and the
  collision checks are still hard constraints.
- **Files:** `nav2/crowd_dwb/src/predictive_critic.cpp` (`kDirectProgressWeight = 0.10`).
- **Usage:** Rebuild with `bash build_nav2.sh`.
- **Notes:** **Behaviour change for `StagedPredictive` (direct route) only.** Aisle and
  crossing controllers are unaffected. Direct-route results from before this change
  are not comparable.

### 2026-12-13 — Realistic IMU and wheel-calibration error profile; EKF heading models (Claude Code, main session)
- **What:** `--sensors realistic` replaces Gazebo's noiseless IMU orientation with a
  consumer MEMS gyro model. The model has white noise, a turn-on bias calibrated out
  at rest, Gauss–Markov bias drift and a 1 % scale error, and publishes the integrated
  gyro as yaw. It also adds a small wheel radius and separation calibration error to the
  DiffDrive odometry. `--ekf-model {fixed,growing,gyro}` selects how the EKF treats IMU
  yaw: an absolute measurement with σ 0.1°, an absolute measurement whose variance grows
  with time and turning, or increments only, with gyro bias and scale states. Two new
  offline tools compare the heading models on recorded data and diagnose localization in
  finished runs.
- **Files:** `simulation/imu_device.py` (new), `simulation/sensor_profile.py` (new),
  `dynamic_avoidance/pose_ekf.py` (new models), `dynamic_avoidance/heading_odom.py`,
  `evaluation/aisle.py` (`--sensors`, `--sensor-seed`, `--ekf-model`),
  `simulation/environment.launch.py` (`sensor_profile`, `sensor_seed`, `robot_sdf`,
  `ekf_model`; the robot is now spawned from a per-run SDF),
  `evaluation/compare_heading_models.py` (new), `evaluation/localization_report.py` (new),
  `tests/test_imu_device.py` (new), `tests/test_compare_heading_models.py` (new).
- **Usage:** README option table under
  [Reproduce the 12-obstacle aisle experiment](README.md#reproduce-the-12-obstacle-aisle-experiment),
  [EKF_COMPARISON.md](EKF_COMPARISON.md) (section on realistic sensors), and the
  docstrings of the two evaluation tools.
- **Notes:** The default stays `--sensors ideal` and `--ekf-model fixed`. In the ideal
  profile the Gazebo IMU yaw is effectively ground truth: measured error σ ≈ 0.004°.
  IMU-based results from the ideal profile are therefore optimistic. Realistic-profile
  runs are saved with `sensors.json`, and `/imu/sim` is in the bag.

### 2026-12-13 — Believed vs actual path plot for the three localization modes (Claude Code, main session)
- **What:** A three-panel figure for wheel-only, IMU-direct and EKF runs. Each panel
  shows the believed `/odom` path against the Gazebo path, with a shared
  position-error-over-time plot. A JSON summary is written next to the figure.
- **Files:** `evaluation/plot_localization.py` (new).
- **Usage:** `python3 -m evaluation.plot_localization OUT.png WHEEL_RUN IMU_RUN EKF_RUN`.
- **Notes:** Wheel-only runs on seed 7 are not repeatable trial to trial. The first
  ~10 s match, including the same ~20° heading error from wheel slip at start-up, and
  later ROS timing makes the runs diverge.

### Before 2026-12-13 — Wheel + IMU pose EKF (earlier session, uncommitted)
- **What:** `--ekf` fuses wheel-odometry increments with IMU yaw in a planar
  `[x, y, yaw]` EKF, as an alternative to the direct heading correction (`--corrected`).
  The two options are mutually exclusive. A paired offline replay compares the two
  estimators on identical recorded inputs, with optional injected heading noise.
- **Files:** `dynamic_avoidance/pose_ekf.py` (new), `dynamic_avoidance/heading_odom.py`,
  `dynamic_avoidance/wheel_travel.py`, `evaluation/aisle.py`,
  `simulation/environment.launch.py`, `evaluation/compare_pose.py` (new),
  `tests/test_pose_ekf.py` (new), `EKF_COMPARISON.md` (new).
- **Usage:** [EKF_COMPARISON.md](EKF_COMPARISON.md).
- **Notes:** The map options (`--filter-walls`, `--map-boxes`) accept either `--corrected`
  or `--ekf`.
