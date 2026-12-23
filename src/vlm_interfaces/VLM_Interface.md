# vlm_interfaces

Message package for the VLM pipeline. Built with `ament_cmake` (message generation), no Python code.

## `VlmWaypoints.msg`

Published by `vlm_waypoint_node` on `/vlm_waypoints`, read by `dwa_node`.

| Field | Type | Meaning |
|---|---|---|
| `header` | `std_msgs/Header` | `stamp` = capture time of the camera image the answer is based on; `frame_id` = `odom` |
| `status` | `string` | what the robot should do (see below) |
| `waypoints` | `geometry_msgs/Point[]` | waypoints in the odom frame (x, y in metres, z = 0); empty unless `status` is `go`. Only the first one is used at the moment |
| `reason` | `string` | the VLM's one-sentence reason, for logs |

**Status values**

| Status | Meaning | What `dwa_node` does |
|---|---|---|
| `go` | target visible (or still being approached), drive to `waypoints[0]` | DWA to the waypoint; `hold` within `waypoint_tolerance` |
| `search_left` / `search_right` | target not visible, turn on the spot to look | fixed turn rate `w_search` |
| `arrived` | geometric arrival at the target | stop |
| `not_found` | searched a full turn without finding the target | stop |

## Check after building

```bash
cd ~/vlm_ws && colcon build --packages-select vlm_interfaces && source install/setup.bash
ros2 interface show vlm_interfaces/msg/VlmWaypoints
```

"Unknown" means the package is not built or `install/setup.bash` is not sourced in this terminal.

---

*Drafted with Claude (Anthropic), reviewed by the author.*