# Hybrid direct route with 12 moving obstacles

Download [replay.html](replay.html) and open it locally. The numbered buttons
jump to the instant the robot's reference circle clears each obstacle along x.
[recording.zip](recording.zip) includes the replay, settings, arena, CSVs and
ROS 2 bag through the first recorded crossing of x = 15 m.

The robot cleared obstacle 12 at about 49.7 s and crossed the finish line at
55.271 s after launch of navigation (simulation time 67.271 s). Gazebo logged
no contact. The closest estimated gap was −0.006 m using bounding circles.
The lateral offset at the line was −0.426 m, outside the 0.18 m goal tolerance.
The [result](result.json) retains the original Nav2 status `nav2_incomplete`.
Time and distance fields describe the excerpt.

This recording comes from the hybrid run before integration with main.
The hybrid controller scores staged speeds as preferences, keeps the live
collision checks and penalizes reverse motion. Forward speed is limited to
0.45 m/s. The supervisor compares braking and escape commands against IMM
forecasts. The bag contains both planner and final velocity commands.

Run from the repository root on ROS 2 Jazzy with Gazebo Harmonic.

```bash
bash project.sh direct --hybrid --kf --record --seed 7 --start-at 12 --bond-timeout 15
```
