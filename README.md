# HN_CPS_THESIS_VIPIN

Code for the bachelor thesis *Hierarchical Vision-Language Control with Formal Safety Guarantees via Data-Driven Reachability Analysis* (TUM Campus Heilbronn, Chair of Cyber-Physical Systems).

A vision-language model (VLM) looks at the robot's camera image and points at the target. A waypoint node turns that pixel into a waypoint in the odometry frame using the LiDAR. A DWA planner drives the robot to the waypoint and produces the 3-step velocity plan that the SafeLLMRA safety layer checks with data-driven reachability analysis.

```
camera + LiDAR + odom ──► vlm_waypoint_node ──/vlm_waypoints──► dwa_node ──/parsed_plan──► safety node ──► /cmd_vel
                                 (VLM, ~1 Hz)                      (10 Hz)                 (SafeLLMRA)
```

For tests without the safety node, `dwa_node` can publish to `/cmd_vel` directly (`direct_cmd_vel:=true`).

## Packages

| Package | What it contains | README |
|---|---|---|
| `vlm_interfaces` | the message `VlmWaypoints` | [src/vlm_interfaces/README.md](src/vlm_interfaces/README.md) |
| `vlm_robot_controller` | `vlm_waypoint_node`, `dwa_node`, and the frozen baseline `VLM_robot_controller` | [src/vlm_robot_controller/README.md](src/vlm_robot_controller/README.md) |

`models/` holds the Gazebo test objects: `green_box.sdf` (the target) and `black_box.sdf` (an obstacle), both 0.4 × 0.4 × 0.5 m.

## Requirements

- Ubuntu 22.04 (tested in WSL2), ROS 2 Humble, Gazebo Classic, TurtleBot3 packages (`waffle_pi`, `TURTLEBOT3_MODEL=waffle_pi`)
- Python: `anthropic` (tested with 2.16.0), `brotli>=1.2` (the Ubuntu 22.04 version is too old for the SDK's HTTP client), OpenCV and `cv_bridge`
- An Anthropic API key in the environment variable `ANTHROPIC_API_KEY`. **Never put the key in a file in this repository.**
- For the safety layer: SafeLLMRA (add the repository URL here) at commit `9e9eee5431ee08830f6524d6b09d2014bc3e343b`, with one local change: the data path in `Turtlebot/pyzonotope/pyzonotope/SafetyLayer.py` (line 74) points to the local clone. The logic is unchanged.

## Build

```bash
cd ~/vlm_ws
colcon build --symlink-install
source install/setup.bash
```

Always build with `--symlink-install` in this workspace; mixing modes breaks the build (fix: delete that package's `build/` and `install/` folders).

## Quick start: VLM + DWA in simulation (no safety node)

Four terminals, all Ubuntu 22.04, each after `cd ~/vlm_ws && source install/setup.bash`.

```bash
# T1: simulation, robot at (-2.0, -1.5)
ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py x_pose:=-2.0 y_pose:=-1.5

# T4: target and obstacle
ros2 run gazebo_ros spawn_entity.py -entity green_box -file ~/vlm_ws/models/green_box.sdf -x 0.5 -y -1.5 -z 0.25
ros2 run gazebo_ros spawn_entity.py -entity black_box -file ~/vlm_ws/models/black_box.sdf -x -1.0 -y -1.25 -z 0.25

# T2: planner, driving the robot directly (start before T3)
ros2 run vlm_robot_controller dwa_node --ros-args -p direct_cmd_vel:=true -p run_label:=my_run_dwa

# T3: waypoint node
PYTHONUNBUFFERED=1 ros2 run vlm_robot_controller vlm_waypoint_node --ros-args \
  -p max_calls:=80 -p use_sim_time:=true -p run_label:=my_run_vlm \
  2>&1 | tee ~/vlm_logs/my_run_vlm_$(date +%Y%m%d_%H%M%S).log
```

Stop with Ctrl+C in T3, then T2, then T1. CSV logs go to `~/vlm_logs` and `~/dwa_logs`, one file per run, named `<run_label>_<date>.csv`.

**Never run `dwa_node` with `direct_cmd_vel:=true` while the safety node is running:** two nodes would command the robot.

## Notes

- ROS 2 silently ignores a parameter that the node does not declare. Check the first log lines (for example `call 1/80`, `direct_cmd_vel = True`) to see that your values were taken.
- Parameter types must match: write `0.5`, not `0`, for decimal parameters.
- `use_sim_time:=true` is needed on the waypoint node so that the logged input ages are in simulation time. The sim clock is published at about 10 Hz, so the ages are only accurate to about ±0.1 s.

---

*This README and the package READMEs were drafted with Claude (Anthropic) and reviewed by the author.*