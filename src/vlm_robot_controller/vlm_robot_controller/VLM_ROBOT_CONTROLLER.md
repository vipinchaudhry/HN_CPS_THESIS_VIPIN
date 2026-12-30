# vlm_robot_controller

Python package (`ament_python`) with the nodes of the VLM pipeline.

| Node | Entry point | Purpose |
|---|---|---|
| `vlm_waypoint_node` | `ros2 run vlm_robot_controller vlm_waypoint_node` | camera image → VLM → pixel → waypoint in odom |
| `dwa_node` | `ros2 run vlm_robot_controller dwa_node` | waypoint → Dynamic Window Approach → 3-step velocity plan |
| `VLM_robot_controller` | `ros2 run vlm_robot_controller VLM_robot_controller` | **frozen baseline**: the SafeLLMRA LLM controller with a camera image added (needs `openai`, `numpy<2`, `pyzonotope`, `custom_msgs`). Not changed any more |

---

## vlm_waypoint_node

Every `min_call_interval` seconds, if there is a new camera image **and** a new LiDAR scan, the node sends the image to a Claude model with a fixed prompt ("go to the green box"). The model answers in a fixed JSON schema (structured outputs): a status (`go`, `search_left`, `search_right`, `arrived`), one pixel `(u, v)` for `go`, and a short reason. Answers are discarded unless `stop_reason` is `end_turn`.

**From pixel to waypoint (`go`):**
1. Bearing from the pixel column: `theta = -atan((u - cx) / fx)` (camera intrinsics from `/camera/camera_info`).
2. The two LiDAR beams on either side of that bearing; the **nearer** valid range is used.
3. Distance from the robot centre to the waypoint: `min(max_waypoint_distance, range - waypoint_to_goal_margin + lidar_offset_x)`; if neither beam hits anything, `max_waypoint_distance`.
4. Waypoint in odom from the robot pose **at the time of the call**.

**Arrival is geometric:** the node, not the VLM, decides arrival. When the computed waypoint distance is ≤ `arrival_tolerance`, it publishes `arrived` and stops calling. A VLM answer `arrived` is only accepted if the straight-ahead beams agree; otherwise it is ignored.

**Target out of view:**
- While the last published waypoint is not reached (farther than `waypoint_tolerance`), a search answer is overridden: the node keeps publishing `go` with that waypoint.
- Once it is reached and the target is still not visible, the node searches towards the side of the image where the target was last seen (pixel `u` in the left or right third); in the middle third, or if the target was never seen, it uses the VLM's direction. The first direction of a search is locked; after a full turn (2π) it publishes `not_found`.

**Topics**

| Direction | Topic | Type |
|---|---|---|
| subscribes | `/camera/image_raw` | `sensor_msgs/Image` |
| subscribes | `/camera/camera_info` | `sensor_msgs/CameraInfo` |
| subscribes | `/scan` | `sensor_msgs/LaserScan` |
| subscribes | `/odom` | `nav_msgs/Odometry` |
| publishes | `/vlm_waypoints` | `vlm_interfaces/VlmWaypoints` |
| publishes | `/vlm_waypoint_marker` | `visualization_msgs/Marker` (sphere at the waypoint, for RViz) |

All subscriptions use queue depth 1: the node only needs the latest message, and a deeper queue fed it old scans after each ~1 s API call.

**Parameters**

| Parameter | Default | Meaning |
|---|---|---|
| `model_name` | `claude-haiku-5-5` | Claude model; thinking is set per model (Haiku: disabled; Sonnet: `between_tools`; Opus: adaptive, effort low) |
| `min_call_interval` | `1.0` s | minimum time between two API calls |
| `max_calls` | `100` | API calls per run, then the node stops calling |
| `max_waypoint_distance` | `2.0` m | cap on the waypoint distance |
| `waypoint_to_goal_margin` | `0.35` m | waypoint distance in front of the target, from the robot centre |
| `arrival_tolerance` | `0.1` m | arrived when the waypoint distance is ≤ this (so the robot centre is ≤ margin + tolerance = 0.40 m from the target) |
| `waypoint_tolerance` | `0.05` m | when the last waypoint counts as reached; keep equal to `dwa_node`'s value |
| `lidar_offset_x` | `-0.064` m | LiDAR position along the robot's x-axis, relative to the odometry reference point (TurtleBot3 waffle_pi: 6.4 cm behind the centre) |
| `run_label` | `test` | prefix of the CSV file name |
| `log_dir` | `~/vlm_logs` | CSV folder |
| `use_sim_time` | `false` (ROS standard) | **set to `true` in simulation**, otherwise the logged ages are wrong by the wall-clock time |

**CSV log (one row per API call):** call number, wall time; stamp and age (sim time now − stamp, at the start of the call) of image, odom and scan; robot pose; VLM status and published status; pixel `u`, `v`; reason; bearing, beam indices and ranges; waypoint distance and position; latency, tokens in/out, stop reason; degrees turned while searching; a note (for example "Kept last waypoint: not reached", "Direction from last u (left third)", "Geometric arrival").

**Known limitations**
- The nearer of the two beams wins, so an object between the robot and the target can catch the waypoint.
- The last-seen side does not expire.
- The waypoint geometry shifts the distance along the beam by `lidar_offset_x`; this is exact straight ahead and off by about `offset × sin(theta)` sideways (2 cm at 20° on the TurtleBot). A robot with a larger offset needs the exact geometry.

---

## dwa_node

A Dynamic Window Approach planner, running every 0.1 s.

1. **Obstacles:** LiDAR hits are converted to points (`lidar_offset_x` applied) and stored in odom on a `memory_cell` grid for `memory_time` seconds within `memory_range`. The memory matters because the LiDAR only covers ±45°: obstacles beside the robot leave the view while it turns.
2. **Dynamic window:** velocities reachable within one cycle from the measured velocity, within `max_v`, `max_w`, `acc_v`, `acc_w`; sampled as `v_samples` × `w_samples` pairs (`w_samples` odd, so ω = 0 is always a candidate).
3. **Rollout:** each pair is simulated as a unicycle for `sim_time` seconds in steps of 0.1 s.
4. **Collision check:** a rollout is rejected if any point comes closer than `collision_limit` to an obstacle point, with `collision_limit = min(robot_radius + clearance_buffer, start_clearance)` (`start_clearance` = current distance to the nearest obstacle point). Outside the buffered radius this is the radius; if noise has already put the robot inside it, only moves that do not get closer are allowed (no deadlock, no creeping closer).
5. **Score:** `-w_goal · distance(rollout end, goal) + w_clearance · min(clearance, 1.0) + w_velocity · v - w_heading · heading_error`; the best pair wins.
6. **Output:** the best `(v, ω)` repeated three times on `/parsed_plan` (the safety layer's 3-step plan format, step 0.1 s); also on `/cmd_vel` if `direct_cmd_vel` is true.

**Behaviour per status:** `go` → DWA, or `hold` (zero command) within `waypoint_tolerance` of the waypoint; `search_left` / `search_right` → turn on the spot at `w_search`; `arrived` / `not_found` / nothing received → stop.

**Topics**

| Direction | Topic | Type |
|---|---|---|
| subscribes | `/odom` | `nav_msgs/Odometry` |
| subscribes | `/scan` | `sensor_msgs/LaserScan` |
| subscribes | `/vlm_waypoints` | `vlm_interfaces/VlmWaypoints` |
| publishes | `/parsed_plan` | `std_msgs/Float64MultiArray` (`[v, ω, v, ω, v, ω]`) |
| publishes | `/cmd_vel` | `geometry_msgs/Twist` (only with `direct_cmd_vel:=true`) |
| publishes | `/dwa_markers` | `visualization_msgs/Marker`: chosen trajectory (blue line) and remembered obstacle points (red); RViz Fixed Frame `odom` |

**Parameters**

| Parameter | Default | Meaning |
|---|---|---|
| `max_v`, `max_w` | `0.1` m/s, `0.5` rad/s | velocity limits (the safety layer clips v to [0, 0.1]) |
| `acc_v`, `acc_w` | `0.5` m/s², `2.0` rad/s² | acceleration limits for the dynamic window |
| `v_samples`, `w_samples` | `6`, `21` | samples per axis (126 candidates) |
| `sim_time` | `5.0` s | rollout length |
| `robot_radius` | `0.27` m | planning radius around the robot centre |
| `clearance_buffer` | `0.015` m | extra clearance for obstacles known only at sampled LiDAR points (a corner can lie between two beams) |
| `waypoint_tolerance` | `0.05` m | hold when this close to the waypoint |
| `weight_of_goal` / `_clearance` / `_velocity` / `_heading` | `1.0` / `0.5` / `0.1` / `0.0` | score weights (heading off: at 0.1 m/s it made the robot stop in front of obstacles) |
| `memory_time` | `30.0` s | how long obstacle points are kept |
| `memory_cell` | `0.05` m | grid cell size (one point per cell) |
| `memory_range` | `1.3` m | obstacle points farther away are dropped |
| `w_search` | `0.3` rad/s | turn rate while searching |
| `lidar_offset_x` | `-0.064` m | as in `vlm_waypoint_node` |
| `direct_cmd_vel` | `false` | also publish to `/cmd_vel` (tests without the safety node only) |
| `run_label`, `log_dir` | `test`, `~/dwa_logs` | CSV name and folder |

**CSV log (one row per 0.1 s cycle):** wall time, odom stamp, `mode` (stop / hold / search_left / search_right / dwa / no_candidate), robot pose and measured v, ω, waypoint and distance, `start_clearance`, `collision_limit`, best v, ω and score, number of collision-free candidates, memory size, planning time in ms.

**Constraints between parameters**
- `waypoint_tolerance` (0.05) < `arrival_tolerance` (0.1): otherwise the planner holds before the waypoint node can declare arrival.
- `waypoint_to_goal_margin` (0.35) > `robot_radius + clearance_buffer` (0.285): otherwise the waypoint lies inside the planner's no-go zone and cannot be reached.

**Known limitations**
- A goal directly behind an obstacle is a local minimum of DWA; it is handled above the planner, not here.
- Near the goal the robot slows down: a full-speed 5 s rollout overshoots a close goal, so slower candidates score better.

---

## Other robots

`lidar_offset_x` depends on the robot. On the SVEA car (simulation, measured with `ros2 run tf2_ros tf2_echo svea_a/base_link svea_a/laser`) it is `+0.385` m; this value is not yet checked on the real car, and the waypoint geometry and search behaviour need changes for a car-like robot (see the limitations above).

---

## Reachability data (TurtleBot3 Waffle Pi, Gazebo)

Data for the reachability model of the safety layer. The node
`data_collection` reads a plan, drives the robot, and records its motion.

### Plans: `turtlebot_vipin_reachability_plans/`
- `turtlebot_driving_commands.csv`: normal driving. All combinations of
  v = 0 to 0.25 m/s and w = 0, ±0.25, ±0.5 rad/s, with gradual changes.
- `turtlebot_braking_commands.csv`: hard stops from different speeds, to
  (0, 0) and to the safety layer's fallback command (0, 0.1).
- `turtlebot_test_commands.csv`: test run with other speeds, turn rates and
  headings. Only for checking, never used in the prepared data.

| Column | Meaning |
|---|---|
| `v` | target linear velocity [m/s] |
| `w` | target angular velocity [rad/s], positive = left |
| `seconds` | how long to hold the target once the command has reached it |
| `change` | `ramp`: at most 0.05 m/s and 0.2 rad/s per step; `hard`: jump immediately |

### Recorded data: `turtlebot_vipin_reachability_data/`
One file per run, named after `run_label`. One row per odometry message
(about 28 Hz). A new command is sent about every 0.1 s.

| Column | Meaning |
|---|---|
| `time` | simulation time since the first message [s] |
| `step` | number of the current command; increases with every command sent |
| `x`, `y` | position in the odom frame [m] |
| `yaw` | heading in the odom frame [rad], from -π to π |
| `cmd_v`, `cmd_w` | command sent [m/s, rad/s] |
| `meas_v`, `meas_w` | velocity measured by odometry [m/s, rad/s] |
| `plan_row` | line of the plan, starting at 1 without the header |

The first row of each `step` holds the robot's state when that command was
sent. The very last row has a `plan_row` one higher than the plan; ignore it.

### Prepared data (`.mat`)
Made from both recordings by `data_preparation_script.py`. One column per
sample, 0.1 s from before to after. Units: m, rad, m/s, rad/s.

1335 samples: columns 1 to 662 are driving, 663 to 1335 braking. If several
samples start from exactly the same state (robot standing still), only the one
with the largest movement is kept. Otherwise the safety layer divides by zero
at start-up.

| File | Variable | Rows |
|---|---|---|
| `X_0T_vipin.mat` | `X_0T` | x, y, cos(yaw), sin(yaw) before |
| `U_vipin.mat` | `U_full` | v, w |
| `X_1T_vipin.mat` | `X_1T` | x, y, cos(yaw), sin(yaw) after |
| `movement_vipin.mat` | `movement` | forward, sideways, turn, seen from the robot (not used by the safety layer) |

### Use in the safety layer
`safety_layer.py` loads the data through `nl_reachability.py`, a copy of
SafeLLMRA's `NLReachability.py`. Only the data files and the number of samples
(`totalsamples`) were changed. If the data is prepared again and the number of
samples changes, update `totalsamples` too.

Starting the safety node takes longer than with the original data (roughly
10 to 30 s), because all samples are compared with each other.