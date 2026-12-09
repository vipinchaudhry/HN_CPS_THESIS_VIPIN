# VLM waypoint answer (thesis W1, Notion "Moving to VLM" Part 8.6)
std_msgs/Header header          # frame_id = "odom", stamp = time the image was captured
string status                   # go | search_left | search_right | arrived | not_found
geometry_msgs/Point[] waypoints # 1-3 points in odom (z = 0); empty unless status = go
string reason                   # the VLM's short reason, for logs