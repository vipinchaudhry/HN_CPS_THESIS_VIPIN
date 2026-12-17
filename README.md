# HN_CPS_THESIS_VIPIN

Code for the bachelor thesis *Hierarchical Vision-Language Control with Formal Safety Guarantees via Data-Driven Reachability Analysis* (Chair of Cyber-Physical Systems, TUM Campus Heilbronn).

## What it does

A vision-language model (VLM) looks at the robot's camera image and picks a target pixel. The node turns that pixel into a waypoint in the `odom` frame. It uses the camera intrinsics for the bearing and the LiDAR for the distance. Each waypoint is published at about 1 Hz together with a status (`go`, `search_left`, `search_right`, `arrived`, `not_found`).

Planned pipeline:

```
camera → VLM waypoint node (~1 Hz) → local planner, DWA (10–20 Hz) → SafeLLMRA safety layer (20–50 Hz) → /cmd_vel
```

Current state: the waypoint node works and has been tested with the robot standing still. The planner and the integration with the safety layer are not implemented yet.

## Repository layout

```
src/
├─ vlm_interfaces/          message package: msg/VlmWaypoints.msg
└─ vlm_robot_controller/
   ├─ vlm_waypoint_node      current node (VLM → waypoint)
   └─ VLM_robot_controller   old velocity node, frozen; adapted from SafeLLMRA's LLM_robot_controller.py
models/
└─ green_box.sdf            test target for Gazebo
```

## Dependencies

- Ubuntu 22.04 (tested in WSL2), ROS 2 Humble, Gazebo Classic
- TurtleBot3 packages (`turtlebot3_gazebo`), model `waffle_pi`
- `cv_bridge`, OpenCV
- Python: `anthropic` (tested with 2.16.0), `brotli>=1.2`. Older Brotli versions make the SDK fail with a misleading "Connection error".
- **SafeLLMRA**: https://github.com/TUM-CPS-HN/SafeLLMRA, commit `9e9eee5431ee08830f6524d6b09d2014bc3e343b`. Built in a separate workspace (`~/safellmra_ws`) that is sourced before this one. It provides the safety layer node and `custom_msgs`.
- Local modification (setup step, not a logic change): in `Turtlebot/pyzonotope/pyzonotope/SafetyLayer.py`, line 74, the hard-coded data path `/home/ali/zonotope/pyzonotope/example` must point to your own clone, e.g. `/home/<user>/SafeLLMRA/Turtlebot/pyzonotope/example`. `pyzonotope` is installed in editable mode (`pip install -e`) from the clone, so this edited file is what runs.
- Only for the frozen `VLM_robot_controller` node: `openai`, `numpy<2`, `pyzonotope` (from SafeLLMRA), and `custom_msgs`. The current `vlm_waypoint_node` needs none of these.

```bash
python3 -m pip install --user anthropic "brotli>=1.2"
```

## Build

```bash
source ~/safellmra_ws/install/setup.bash   # underlay (SafeLLMRA)
cd ~/vlm_ws
colcon build --symlink-install
source install/setup.bash
```

Always build with `--symlink-install`. Mixing it with plain builds breaks the build folders; if that happens, delete `build/<pkg>` and `install/<pkg>` and rebuild.

## Run

Terminal 1, simulation:
```bash
export TURTLEBOT3_MODEL=waffle_pi
ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py
```

Optional, a test target:
```bash
ros2 run gazebo_ros spawn_entity.py -entity green_box -file ~/vlm_ws/models/green_box.sdf -x 0.0 -y -1.5 -z 0.25
```

Terminal 2, waypoint node (one labelled run; the log file name includes the start time):
```bash
cd ~/vlm_ws && source install/setup.bash
PYTHONUNBUFFERED=1 ros2 run vlm_robot_controller vlm_waypoint_node \
  --ros-args -p max_calls:=10 -p run_label:=my_test \
  2>&1 | tee ~/vlm_logs/my_test_$(date +%Y%m%d_%H%M%S).log
```

Inspect:
```bash
ros2 topic echo /vlm_waypoints
rviz2    # Fixed Frame: odom; add Marker /vlm_waypoint_marker and LaserScan /scan
```

## Topics

| Direction | Topic | Type |
|---|---|---|
| in | `/camera/image_raw` | `sensor_msgs/Image` |
| in | `/camera/camera_info` | `sensor_msgs/CameraInfo` |
| in | `/scan` | `sensor_msgs/LaserScan` |
| in | `/odom` | `nav_msgs/Odometry` |
| out | `/vlm_waypoints` | `vlm_interfaces/VlmWaypoints` |
| out | `/vlm_waypoint_marker` | `visualization_msgs/Marker` (frame `odom`) |

`VlmWaypoints`: `header` (frame `odom`, stamp = image capture time), `status`, `waypoints` (1–3 points, empty unless `go`), `reason`.

## Parameters

| Name | Default | Unit | Meaning |
|---|---|---|---|
| `min_call_interval` | 1.0 | s | minimum time between two VLM calls |
| `max_calls` | 100 | calls | the node stops calling the VLM after this many calls |
| `max_waypoint_distance` | 2.0 | m | maximum distance of a waypoint from the robot |
| `waypoint_to_goal_margin` | 0.3 | m | distance kept to the obstacle the waypoint points at (placeholder, not tuned) |
| `arrival_tolerance` | 0.1 | m | If the robot is within this distance of the waypoint we count it as arrived |
| `model_name` | `claude-haiku-5-5` | | VLM model ("Haiku: thinking disabled; Sonnet: between_tools (no thinking); Opus: adaptive at low effort (cannot be disabled).)|
| `run_label` | | | name prefix of the CSV log |
| `log_dir` | `~/vlm_logs` | | folder for the CSV logs |

## API key

The node reads the key from the environment variable `ANTHROPIC_API_KEY`. Set it in your shell (for example in `~/.bashrc`). **Never commit a key to this repository.** Check that it is set without printing it:

```bash
echo ${#ANTHROPIC_API_KEY}   # length; 0 = not set
```

## Known limitations

- The robot has only been tested standing still.
- Ticks with a stale image or scan are skipped. The robot pose can still be up to ~1 s old after a slow API call, because the call blocks the callbacks. This needs fixing before the robot drives.
- The arrival check uses only the centre LiDAR beam.

## Acknowledgements

The safety layer and the frozen `VLM_robot_controller` node are based on SafeLLMRA (Hafez, Naderi Akhormeh, Hegazy, Alanwar, *Safe LLM-Controlled Robots with Formal Guarantees via Reachability Analysis*, arXiv:2503.03911).

This README was drafted with the help of an AI assistant (Claude) and checked by the author.