import rclpy
import time
from rclpy.node import Node
import math
from nav_msgs.msg import Odometry  # Import Odometry message
from sensor_msgs.msg import LaserScan # Import LaserScan message
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2, base64
import json
import anthropic
from sensor_msgs.msg import CameraInfo
from visualization_msgs.msg import Marker
from vlm_interfaces.msg import VlmWaypoints
from geometry_msgs.msg import Point

import csv, os
from datetime import datetime

# This is to make the VLM output in this schema. 
SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string",
                   "enum": ["go", "search_left", "search_right", "arrived"]},
        "waypoints": {"type": "array",
                      "items": {"type": "object",
                                "properties": {"u": {"type": "integer"},
                                               "v": {"type": "integer"}},
                                "required": ["u", "v"],
                                "additionalProperties": False}},
        "reason": {"type": "string"},
    },
    "required": ["status", "waypoints", "reason"],
    "additionalProperties": False,
}

# This is for the CSV files. We want the outputs put in csv files, so I can put it in the thesis as diagrams.
FIELDS = [
    "call", "wall_time",
    "image_stamp", "odom_stamp",
    "x", "y", "yaw",
    "vlm_status", "published_status", "u", "v", "reason",
    "theta", "beam_lower", "beam_higher", "range_lower", "range_higher",
    "distance", "wp_x", "wp_y",
    "latency_s", "tokens_in", "tokens_out", "stop_reason",
    "turned_deg", "note",
]

def stamp_to_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9

# new imports for image subscription


class VLMWaypointNode(Node):
    def __init__(self):
        super().__init__('vlm_waypoint_node')       
        self.task_goal = "green box"
        self.task_done = False
        self.client = anthropic.Anthropic()
        self.bridge = CvBridge()
        self.marker_publisher = self.create_publisher(Marker, '/vlm_waypoint_marker', 10)


        # CSV logging directory
        self.declare_parameter('log_dir', '~/vlm_logs')
        log_dir = self.get_parameter('log_dir').value

        folder = os.path.expanduser(log_dir)
        os.makedirs(folder, exist_ok=True)

        
        self.declare_parameter('run_label', 'test')
        label = self.get_parameter('run_label').value # we decalre it here so we can change it every time from terminal simply
        filename = f"{label}_" + datetime.now().strftime("%Y%m%d_%H%M%S.csv")

        # Unique filename for this run
        #filename = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f.csv")
        path = os.path.join(folder, filename)

        # Open CSV and write header
        self.csv_file = open(path, 'x', newline='') # remember to close at the end in main
        self.csv_writer = csv.DictWriter(
            self.csv_file,
            fieldnames=FIELDS,
            restval=''
        )
        self.csv_writer.writeheader()

        self.get_logger().info(f"CSV logging to: {path}")

        self.locked_turning_direction = None  # first turning direction per turn is locked so that we dont oscillate
        self.previous_search_angle = None     # the angle of the turning, not search_left or search_right; initially none (i.e. turn 1 doesnt have a previous angle)
        self.accumulated_turn = 0.0           # total accumulated search, make robot give up after 2pi
        self.give_up = False                  # give up flag

    
        self.fx = None # camera´s focal length in pixels (530.47)
        self.cx = None # optical center (320.5) # almost the image center
       
        
        # parameters: declare once (name + default), then read
        # this is because parameters can be changed at runtime in terminal for example
        self.declare_parameter('min_gap', 1.0)
        self.declare_parameter('call_cap', 100)
        self.declare_parameter('max_step', 2.0)
        self.declare_parameter('model_name', 'claude-haiku-5-5')
        self.declare_parameter('margin', 0.3)
        self.declare_parameter('arrival_tolerance', 0.1)#meters
        

        self.min_gap = self.get_parameter('min_gap').get_parameter_value().double_value
        self.call_cap = self.get_parameter('call_cap').get_parameter_value().integer_value
        self.max_step = self.get_parameter('max_step').get_parameter_value().double_value
        self.model_name = self.get_parameter('model_name').get_parameter_value().string_value 
        self.margin = self.get_parameter('margin').get_parameter_value().double_value
        self.arrival_tolerance = self.get_parameter('arrival_tolerance').get_parameter_value().double_value
        

        self.cap_reached = False
        self.call_counter = 0
        self.last_call_time = None # time of last LLM call

        # None, not 0.0 because that is a valid position
        self.latest_image = None
        self.latest_scan = None
        self.latest_odom = None

        self.last_img_stamp = None  # Timestamp of the last image processed
        self.last_scan_stamp = None 

        # subcriptions
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)   # 10 = queue size
        self.scan_subscription = self.create_subscription(LaserScan,'/scan', self.laser_scan_callback,20)
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_callback, 10)


        # publisher with your own message type
        self.pub = self.create_publisher(VlmWaypoints, '/vlm_waypoints', 10)

        # timer: calls self.tick every 0.1 s
        self.create_timer(0.1, self.tick)
        

    def image_callback(self, msg): 
        self.latest_image = msg

    def laser_scan_callback(self, msg):
        self.latest_scan = msg

    def camera_info_callback(self, msg):
        self.fx = msg.k[0]
        self.cx = msg.k[2]

    def odom_callback(self, msg):
        self.latest_odom = msg
        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)

    def build_prompt(self):
        # build the prompt for the LLM
        prompt = f"""
        You see the robot´s front camera image. Your task is to navigate the robot to the goal: {self.task_goal}.
        You are given an image with dimensions {self.latest_image.width}x{self.latest_image.height} pixels.
        You must tell us go (target is visible), search_left/search_right (it isn't visible, and you'd look this way) or arrived (robot is right in front of it). You must also
        give us 1 waypoint for go, empty list otherwise. These will be coordinates (u,v) based on the pixels. u from 0 - 639 (left to right),
        and v from 0 - 479 (top to bottom). Point at the target itself, near the center. Add one short sentence as reasoning.
        """
        return prompt
    
    def call_vlm(self, image_b64):
        timing_start = time.monotonic()
        try:
            # this if block here to test with different models since they have different things
            output_config = {"format": {"type": "json_schema", "schema": SCHEMA}}
            max_tokens = 300
            if "opus" in self.model_name:
                thinking = {"type": "adaptive"}
                output_config["effort"] = "low"
                max_tokens = 2000          # thinking tokens count against max_tokens
            elif "sonnet" in self.model_name:
                thinking = {"type": "between_tools"}
            else:
                thinking = {"type": "disabled"}

            response = self.client.messages.create(
                model = self.model_name,
                max_tokens = max_tokens,
                thinking = thinking,
                output_config = output_config,
                messages = [
                                {"role" : "user",
                                "content" : [
                                            {   "type" : "image",
                                                "source" : {"type" : "base64",
                                                       "media_type" : "image/jpeg",
                                                       "data" : image_b64}},

                                            {"type" : "text",
                                             "text" : self.build_prompt()}
                                            ]
                                }
                            ]
            )
            
            timing_end = time.monotonic()
            latency = timing_end - timing_start

            # Save API information in CSV
            self.row["latency_s"] = round(latency, 3)
            self.row["tokens_in"] = response.usage.input_tokens
            self.row["tokens_out"] = response.usage.output_tokens
            self.row["stop_reason"] = response.stop_reason

            self.block.append(
                f"{'api':<9}: latency = {latency:.2f}s || "
                f"tokens_in = {response.usage.input_tokens} || "
                f"tokens_out = {response.usage.output_tokens} || "
                f"stop_reason = {response.stop_reason}"
            )
            
            
            if response.stop_reason != "end_turn":
                self.block.append(f"{'api':<9}: answer discarded, stop_reason = {response.stop_reason}")
                self.row["note"] = f"Answer discarded: {response.stop_reason}"
                return None

            text = next(b.text for b in response.content if b.type == "text")
            #data = json.loads(response.content[0].text)   # → dict: data["status"], data["waypoints"], data["reason"]
            data = json.loads(text)


        except Exception as e:
            timing_end = time.monotonic()

            self.row["latency_s"] = round(timing_end - timing_start, 3)
            self.row["note"] = f"API error: {e}"

            
            self.block.append(f"{'api':<9}: ERROR calling {self.model_name}: {e}")
            self.block.append(f"{'api':<9}: elapsed = {timing_end - timing_start:.2f}s")
            return None


        return data
    
    def tick(self):

        if self.latest_image is None or self.latest_scan is None or self.latest_odom is None or self.fx is None or self.cx is None:
            self.get_logger().info(
                "Waiting for image, scan, odometry and camera info...",
                throttle_duration_sec=2.0
            )
            return
        
        if self.cap_reached:
            return

        if self.call_counter >= self.call_cap:
            self.get_logger().info(f"Counter exceeded {self.call_cap}. No further processing.")
            self.cap_reached = True
            return #"Counter exceeded. No further processing."

        if self.last_call_time is not None and (time.monotonic() - self.last_call_time) < self.min_gap:
            return

        if self.give_up: # we turned in a 360° and couldnt find the box 
            return

        if self.task_done: #we reached the box
            return

        # Check whether a new camera image is available
        # if we are using the previous one just return and its an empty tick
        image = self.latest_image
        img_stamp = (image.header.stamp.sec, image.header.stamp.nanosec)

        if img_stamp == self.last_img_stamp:
            return

        scan_stamp = (self.latest_scan.header.stamp.sec, self.latest_scan.header.stamp.nanosec)

        if scan_stamp == self.last_scan_stamp:
            return
        
        self.call_counter += 1

        # for clean logs im using this format:
        self.block = [f"\n=============== call {self.call_counter}/{self.call_cap} ==============="]

        #image = self.latest_image
        scan = self.latest_scan
        odom = self.latest_odom
        x, y, yaw = self.x_pos, self.y_pos, self.yaw

        # Create a fresh CSV row for this call
        self.row = {
            "call": self.call_counter,
            "wall_time": datetime.now().isoformat(timespec='milliseconds'),

            "image_stamp": stamp_to_seconds(image.header.stamp),
            "odom_stamp": stamp_to_seconds(odom.header.stamp),

            "x": x,
            "y": y,
            "yaw": yaw,

            "note": "",
        }

        
        self.last_call_time = time.monotonic()

        # we need this 3 step thingy because we need the image as text.
        try:
            cv_image = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
            success, buffer = cv2.imencode('.jpg', cv_image)
            if not success:
                self.block.append("image    : ERROR encoding image")
                self.row["note"] = "Image encoding failed"
                self.flush_block()
                return
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')

            
        except Exception as e:
                    self.block.append(f"image    : ERROR converting image: {e}")
                    self.row["note"] = f"Image conversion failed: {e}"
                    self.flush_block()
                    return

        self.last_img_stamp = img_stamp
        self.last_scan_stamp = scan_stamp

        data = self.call_vlm(jpg_as_text)

        if data is None:
            self.flush_block() 
            return
        
        # Record VLM answer
        self.row["vlm_status"] = data["status"]
        self.row["reason"] = data["reason"]

        # Only the first waypoint (might expand to 3 later)
        if data["waypoints"]:
            self.row["u"] = data["waypoints"][0]["u"]
            self.row["v"] = data["waypoints"][0]["v"]

        
        self.block.append(
            f"{'answer':<9}: status = {data['status']} || "
            f"pixels = {[(p['u'], p['v']) for p in data['waypoints']]}"
        )

        self.block.append(
            f"{'reason':<9}: {data['reason']}"
        )

        self.block.append(
            f"{'pose':<9}: ({x:.2f}, {y:.2f}, {yaw:.2f})"
        )

        if data["status"] not in ("go", "search_left", "search_right", "arrived"):
            self.block.append("Check: Invalid status")
            self.row["note"] = "Invalid VLM status"
            self.flush_block()
            return
        
        if data["status"] == "go":

            if len(data["waypoints"]) > 3 or len(data["waypoints"]) < 1:
                self.block.append("Check: Invalid number of waypoints")
                self.row["note"] = "Expected exactly one waypoint"
                self.flush_block()
                return

            for waypoint in data["waypoints"]:
                if (waypoint["u"] < 0) or (waypoint["u"] > 639) or (waypoint["v"] < 0) or (waypoint["v"] > 479):
                    self.block.append(f"Check: Coordinates out of range: ({waypoint['u']}, {waypoint['v']})")
                    self.row["note"] = "Waypoint coordinates out of range"
                    self.flush_block()
                    return
            

            waypoints_xyz = []
            arrived_geometrically = False # need because VLM says arrived even though we can go closer

            for i, waypoint in enumerate(data["waypoints"], start=1):
                point, distance = self.pixel_to_odom(
                    waypoint["u"], scan, x, y, yaw
                )
                if point is None:
                    self.block.append("No valid waypoints") # right now we get only 1 waypoint
                    continue
                
                if (distance <= self.arrival_tolerance): 
                    if i == 1: # only check the first waypoint, drop the others (in case we expand to 3)
                        arrived_geometrically = True
                        self.block.append("Geometric arrival achieved.")
                        break
                    else:
                        self.block.append("waypoint dropped")
                        continue

                waypoints_xyz.append(point)

            if arrived_geometrically:
                waypoints_xyz = []
                published_status = "arrived"
                self.task_done = True
                self.block.append(f"Geometric arrival (<= {self.arrival_tolerance}m)")
                self.row["note"] = f"Geometric arrival (<= {self.arrival_tolerance}m)"
                self.row["published_status"] = published_status

            elif not waypoints_xyz:
                self.block.append("Check: No valid waypoints after conversion")
                if not self.row["note"]:
                    self.row["note"] = "No valid waypoints after conversion"
                self.flush_block()
                return
            else:
                marker = Marker()
                marker.header.stamp = image.header.stamp
                marker.header.frame_id = 'odom'
                marker.ns = 'vlm'
                marker.id = 0 # we use the same id, so every next sphere (waypoint) replaces the previous one
                marker.type = Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position = waypoints_xyz[0] # the waypoint is where the marker should be
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = marker.scale.z = 0.15 #sphere of diameter 15cm (fits in a 15x15x15cm box)
                marker.color.r = 0.87
                marker.color.g = 0.96
                marker.color.b = 0.55
                marker.color.a = 1.0
                self.marker_publisher.publish(marker)


                

            # on a go, we reset all value
            self.accumulated_turn = 0.0
            self.give_up = False
            self.locked_turning_direction = None
            self.previous_search_angle = None
            published_status = "go"
            self.row["published_status"] = published_status 

        elif (data["status"] == "search_left") or (data["status"] == "search_right"):
            waypoints_xyz = []
            
            if (self.locked_turning_direction is None):
                self.locked_turning_direction = data["status"]

            if (self.previous_search_angle is not None): # its only none on the first turn, since it hasnt turned yet
                yaw_now  = yaw # not self.yaw
                yaw_prev = self.previous_search_angle
                difference = yaw_now - yaw_prev
                delta = math.atan2(math.sin(difference), math.cos(difference))
                self.accumulated_turn += abs(delta)
            
            published_status = self.locked_turning_direction    
            self.previous_search_angle = yaw # snapshot yaw not self.yaw


            # if we get to 360° then we "give up". the actual stop happens on the next api call since thats when the flag is checked
            if (self.accumulated_turn >= 2 * math.pi):
                published_status = "not_found"
                self.give_up = True

            self.row["published_status"] = published_status
            self.row["turned_deg"] = math.degrees(self.accumulated_turn)

            self.block.append(f"{'search':<9}: vlm_status = {data['status']} || published_locked_status = {published_status} || total_turned = {math.degrees(self.accumulated_turn):.0f}°")
        
        else : # i.e. when status is "arrived"
            waypoints_xyz = []
            point, distance = self.pixel_to_odom(self.cx, scan, x, y, yaw)
            if (point is not None) and (distance <= self.arrival_tolerance):
                waypoints_xyz = []
                published_status = "arrived"
                self.task_done = True
                self.block.append(f"Geometric arrival (<= {self.arrival_tolerance}m)")
                self.row["note"] = f"Geometric arrival (<= {self.arrival_tolerance}m)"
                self.row["published_status"] = published_status
            else:
                published_status = ""
                self.block.append("VLM said arrived, ignored (arrival is geometric)")
                self.row["note"] = "VLM said arrived, ignored (arrival is geometric)"
                self.row["published_status"] = published_status
                self.flush_block()
                return


        # building the message
        msg = VlmWaypoints()
        msg.header.stamp = image.header.stamp   # capture time
        msg.header.frame_id = 'odom'
        msg.status = published_status
        msg.waypoints = waypoints_xyz
        msg.reason = data["reason"]      
        self.pub.publish(msg)
        self.flush_block()


    def pixel_to_odom(self, u, scan, x, y, yaw):

        theta = -math.atan((u - self.cx) / self.fx)

        beam_index = ((theta - scan.angle_min) / scan.angle_increment)

        lower_index = math.floor(beam_index)
        upper_index = math.ceil(beam_index)

        # CSV: camera angle and corresponding LiDAR beams
        self.row["theta"] = theta
        self.row["beam_lower"] = lower_index
        self.row["beam_higher"] = upper_index

        if not (0 <= lower_index < len(scan.ranges) and 0 <= upper_index < len(scan.ranges)): # if indices not in range return none for point and distance
            self.block.append(f"geometry : invalid beam indices ({lower_index}, {upper_index})")
            self.row["note"] = "Invalid LiDAR beam indices"
            return None, None

            # Read both LiDAR measurements
        lower_range = scan.ranges[lower_index]
        upper_range = scan.ranges[upper_index]

        # CSV: raw LiDAR measurements
        self.row["range_lower"]  = lower_range
        self.row["range_higher"] = upper_range

        # store the distances that arent infinite or nan.
        valid_distances = [distance for distance in (lower_range, upper_range) if not (math.isinf(distance) or math.isnan(distance))]

        if not valid_distances:
            distance = self.max_step
        else:
            distance = min(self.max_step, min(valid_distances) - self.margin)
            

        

        # CSV: calculated distance
        self.row["distance"] = distance

        # waypoint:
        waypoint_x = x + distance * math.cos(yaw + theta)
        waypoint_y = y + distance * math.sin(yaw + theta)

        # CSV: calculated waypoint coordinates
        self.row["wp_x"] = waypoint_x
        self.row["wp_y"] = waypoint_y

        self.block.append(
            f"{'geometry':<9}: theta = {theta:.4f} ||"
            f"beams = ({lower_index}, {upper_index}) ||"
            f"ranges = ({lower_range:.3f}, {upper_range:.3f}) ||"
            f"distance = {distance:.3f}"
        )

        self.block.append(
            f"{'waypoint':<9}: ({waypoint_x:.3f}, {waypoint_y:.3f})")

        
        return Point(x = waypoint_x, y = waypoint_y, z = 0.0), distance

    def flush_block(self):
        # logic here is as follows:
        # every log appends to a list called block; the output is a neatly arranged block of info
        # at the end of the code (any place where it would stop that call basically), we call flush_block
        # this function joins everything with "\n" and actually prints it to the terminal
        # then it resets the block for the next api call

        if not hasattr(self, "block") or not self.block:
            return

        # i want the ==== to be blue, so that seperation of blocks is more clear. also made the start on blue
        BLUE = "\033[94m"
        RESET = "\033[0m"

        call_number = self.call_counter

        self.block.append(f"{BLUE}=============== end call {call_number} ==============={RESET}")

        self.block[0] = f"{BLUE}{self.block[0]}{RESET}"

        self.get_logger().info("\n".join(self.block))

        # Write this call's data to CSV
        if hasattr(self, "row") and self.row is not None:
            self.csv_writer.writerow(self.row)
            self.csv_file.flush()
            self.row = None

        self.block = []

        

def main(args=None):

    rclpy.init(args=args)
    node = VLMWaypointNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.csv_file.close()  
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()