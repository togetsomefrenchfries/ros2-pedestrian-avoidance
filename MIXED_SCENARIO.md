# Mixed motion scenario and Mahalanobis association

Run from the repository directory:

```bash
bash project.sh straight --gui
```

For wheel/IMU pose EKF instead of direct IMU heading:

```bash
bash run_aisle.sh --scenario mixed6 --ekf --align --filter-walls --local-goal --gui
```

The original `crowd12` remains the default. `mixed6` uses a straight centerline
route from (0, 0) to (15, 0), so the robot encounters all six motion lanes.
It retains the room, navigation sensors and normal
0.22 m/s Predictive controller. It does not enable the separate faster direct-route
staging controller. Previously moving tracks remain prediction-eligible during
stops, until normal track expiry (`--retain-stopped`).
The old two fixed boxes are omitted from this fixture and its controller map.
Six lanes contain 6–8 active cylinders (radius 0.19 m, height 0.60 m).
They represent pedestrians geometrically; no human mesh or belt mechanism is required.

| Lane center x (m) | Motion | Speed (m/s) | Timing and extent |
| --- | --- | --- | --- |
| 1.2 | Straight belt, perpendicular to robot route | 0.42 constant | 6.8 m passage, spawn every 12 s, lifetime 16.19 s |
| 3.4 | Straight belt, tilted 10 degrees from perpendicular | 0.42 constant | 6.905 m passage, lifetime 16.44 s, births offset by 6 s |
| 5.6 | Simple harmonic, transverse | 0.36 peak | Amplitude 1.8 m, period 31.42 s, phase 0.7 rad |
| 7.8 | Simple harmonic, transverse | 0.42 peak | Amplitude 1.8 m, period 26.93 s, phase 2.2 rad |
| 10.0 | Smooth back-and-forth on a 45-degree arc | 0.40 peak | Radius 4.584 m, one-way arc length 3.6 m, period 28.27 s |
| 12.2 | Straight stop-and-go | 0.40 moving, 0 stopped | y = -1.8 to +1.8 m; 3 s pauses at y = 0 and both endpoints; 30 s cycle |

The highest configured obstacle speed is **0.42 m/s**, below the independent
0.44 m/s test cap and the requested strict limit of 0.45 m/s. This replaces the
earlier 1.5-times-robot-speed limit. The robot remains limited to 0.22 m/s.
Its origin is unchanged. All six original lanes are translated 1 m toward the
robot start, preserving their 2.2 m center spacing. The first lane is 1.2 m ahead.
Both belts begin at y = -3.4 m and end at y = +3.4 m, leaving 0.09 m between
the cylinder surface and the inner wall at y = +/-3.68 m. The tilted belt is
slightly longer so both belts reach the same room-edge coordinates.

The belts are prefilled at time zero. Each passage has a unique Gazebo model
name and is removed at the exit; no existing target teleports back to the entry.
Spawn/removal are lifecycle events, not velocities. The entry/exit locations are
away from the nominal robot centerline but may be visible to LiDAR. The complete
schedule is deterministic in simulation time; `--seed` does not change `mixed6`
motion. Vary `--start` for different encounter timing and keep it paired across
controller comparisons.

The arc uses `theta = (pi/8) sin((0.40/1.8)t + 1.1)` and radius
`3.6/(pi/4)`. Thus its full endpoint-to-endpoint arc length equals the 3.6 m
endpoint span of each sinusoidal lane, and tangential speed never exceeds 0.40 m/s.

## Simulation implementation and limits

`simulation/mixed_motion.py` sends prescribed poses at 50 Hz simulation time
through Gazebo Harmonic's [UserCommands services](https://gazebosim.org/api/sim/8/classgz_1_1sim_1_1systems_1_1UserCommands.html).
These fixtures have visual and collision geometry and static bodies moved by
pose commands. Contact sensors stay on the persistent robot so deleting a belt
body cannot remove a sensor publishing the shared contact topic. They are
kinematic test obstacles, not people
accelerated by forces or pushed by the robot. Motion commands are discretized
(at most 8.4 mm per nominal tick); service scheduling can delay updates, so the
analytic speed bounds describe commanded trajectories rather than a certified
instantaneous physics velocity. Spawn/remove/service failure terminates the
motion process and launch rather than silently freezing the scene.

`evaluation/mixed_truth.py` independently records `obstacle_truth.csv` from
Gazebo poses and terminates on circular footprint overlap: center distance
at most 0.105 m (robot) + 0.19 m (obstacle). This is the project's circular
evaluation footprint, not a claim that a physical contact message was received.
Contact messages remain enabled, but the overlap referee covers missed contact
events observed during integration checks. Its only ROS output is the collision
termination event; it supplies no poses or IDs to navigation.

The scenario consumes simulation time only. Ground-truth names and commanded
positions are not sent to the tracker. Robot sensing still uses LiDAR. Static
kinematic models must be observed on `/world/crowd/pose/info`, not only
`dynamic_pose/info`, when independently checking obstacle truth. The existing
aisle `truth.csv` records the robot only. Replay tools that reconstruct old
sinusoidal routes need explicit mixed-fixture support before use with these runs.

## Association change

After prediction, for track i and measured centroid z:

```text
innovation = z - predicted_position
S = predicted_position_covariance + R
d_squared = innovation.T solve(S, innovation)
R = (0.04 m)^2 I
```

Gate on `d_squared <= 9.21034`, the 99% chi-square threshold with two
degrees of freedom. Hungarian assignment minimizes squared Mahalanobis cost
over admissible pairs, with explicit unmatched alternatives. A new track is
created for each unmatched observation. The Kalman correction uses the same R.
The old Euclidean matching gate is removed. Existing expiry and motion-label
rules remain unchanged.

This is a statistical data-association gate, not a 99% collision safety guarantee.
Its statistical interpretation assumes calibrated Gaussian innovation errors;
the current Q/R and LiDAR surface-centroid bias still need empirical validation.
The DWB collision geometry and uncertainty safety-margin critic are unchanged.

Run regressions with `bash project.sh test`. Scenario tests cover population,
birth/death identity, speed bounds, arc length, stops and SDF collision geometry.
Tracking tests cover directional uncertainty, a statistically preferred match
that is farther in Euclidean distance, unmatched observations and exclusivity.

Prior-layout validation: 69 Python tests and one C++ CTest passed. A headless straight smoke
test verified spawning/removal, measured obstacle motion, navigation startup,
truth logging and deliberate-overlap termination. The injected collision is
marked by `CONTACT_INJECTION.txt` in its run folder and is not a navigation
benchmark. Full-route success and performance improvements are not yet established.
