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
    "image_stamp", "image_age", 
    "odom_stamp",  "odom_age", 
    "scan_stamp", "scan_age",
    "robot_x", "robot_y", "robot_yaw",
    "vlm_status", "published_status", "u", "v", "reason",
    "theta", "beam_index_lower", "beam_index_upper", "range_lower", "range_upper",
    "distance_to_waypoint", "wp_x", "wp_y",
    "latency_s", "tokens_in", "tokens_out", "stop_reason",
    "turned_deg", "note",
]

def stamp_to_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9

# new imports for image subscription


class VLMWaypointNode(Node):
    def __init__(self):
        super().__init__('vlm_waypoint_node')    

        self.goal_name = "green box"
        self.goal_reached = False
        self.client = anthropic.Anthropic()
        self.bridge = CvBridge()
        self.marker_publisher = self.create_publisher(Marker, '/vlm_waypoint_marker', 10)

        self.last_u                = None
        self.last_waypoint         = None
        self.last_waypoint_reached = False

        ###################################### CSV Logging Directory #####################################################        
        
        self.declare_parameter('log_dir', '~/vlm_logs')
        log_dir = self.get_parameter('log_dir').value

        folder = os.path.expanduser(log_dir)
        os.makedirs(folder, exist_ok=True)

        # CSV parameters so we can change from the terminal itself
        self.declare_parameter('run_label', 'test')
        label = self.get_parameter('run_label').value
        filename = f"{label}_" + datetime.now().strftime("%Y%m%d_%H%M%S.csv")

        # Unique filename for this run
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

        ##################################################################################################################



        self.locked_search_direction = None  # first turning direction per turn is locked so that we dont oscillate
        self.previous_search_yaw     = None  # the angle of the turning, not search_left or search_right; initially none (i.e. turn 1 doesnt have a previous angle)
        self.search_turn_total       = 0.0   # total accumulated search, make robot give up after 2pi
        self.search_failed           = False # give up flag

    
        self.fx = None # camera´s focal length in pixels (530.47)
        self.cx = None # optical center (320.5) # almost the image center
       
        
        # parameters: declare once (name + default), then read
        # this is because parameters can be changed at runtime in terminal for example
        self.declare_parameter('min_call_interval', 1.0)
        self.declare_parameter('max_calls', 100)
        self.declare_parameter('max_waypoint_distance', 2.0)
        self.declare_parameter('model_name', 'claude-haiku-5-5')
        self.declare_parameter('waypoint_to_goal_margin', 0.35)
        self.declare_parameter('arrival_tolerance', 0.1) # m
        self.declare_parameter('lidar_offset_x', -0.064)
        self.declare_parameter('waypoint_tolerance', 0.05) # within 0.05m of waypoint -> stop
        

        self.min_call_interval       = self.get_parameter('min_call_interval').get_parameter_value().double_value
        self.max_calls               = self.get_parameter('max_calls').get_parameter_value().integer_value
        self.max_waypoint_distance   = self.get_parameter('max_waypoint_distance').get_parameter_value().double_value
        self.model_name              = self.get_parameter('model_name').get_parameter_value().string_value 
        self.waypoint_to_goal_margin = self.get_parameter('waypoint_to_goal_margin').get_parameter_value().double_value
        self.arrival_tolerance       = self.get_parameter('arrival_tolerance').get_parameter_value().double_value
        self.lidar_offset_x          = self.get_parameter('lidar_offset_x').get_parameter_value().double_value
        self.waypoint_tolerance      = self.get_parameter('waypoint_tolerance').get_parameter_value().double_value


        self.cap_reached    = False
        self.call_counter   = 0
        self.last_call_time = None # time of last LLM call

        # None, because 0.0 is a valid position
        self.latest_image = None
        self.latest_scan  = None
        self.latest_odom  = None

        self.last_img_stamp  = None  # Timestamp of the last image processed
        self.last_scan_stamp = None 

        # subcriptions
        self.create_subscription(Image,      '/camera/image_raw',   self.image_callback,       1) # 1 = queue size (depth)
        self.create_subscription(LaserScan,  '/scan',               self.laser_scan_callback,  1)
        self.create_subscription(Odometry,   '/odom',               self.odom_callback,        1)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_callback, 1) # here info doesnt change, 
                                                                                                  # so depth doesnt matter


        # publisher with your own message type
        self.waypoint_publisher = self.create_publisher(VlmWaypoints, '/vlm_waypoints', 10)

        
        self.create_timer(0.1, self.tick) # calls self.tick every 0.1s
        
    ####################### Callback Functions, one per subscription##################################################
    def image_callback(self, msg): 
        self.latest_image = msg

    def laser_scan_callback(self, msg):
        self.latest_scan = msg

    def camera_info_callback(self, msg):
        self.fx = msg.k[0]
        self.cx = msg.k[2]

    def odom_callback(self, msg):
        self.latest_odom = msg
        self.odom_x = msg.pose.pose.position.x
        self.odom_y = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny_cosp, cosy_cosp)
    ##################################################################################################################

    def build_prompt(self):
        # build the prompt for the LLM
        prompt = f"""
        You see the robot's front camera image. Your task is to navigate the robot to the goal: {self.goal_name}.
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
            self.csv_row["latency_s"] = round(latency, 3)
            self.csv_row["tokens_in"] = response.usage.input_tokens
            self.csv_row["tokens_out"] = response.usage.output_tokens
            self.csv_row["stop_reason"] = response.stop_reason

            # Save information to print in terminal
            self.log_lines.append(
                f"{'api':<9}: latency = {latency:.2f}s || "
                f"tokens_in = {response.usage.input_tokens} || "
                f"tokens_out = {response.usage.output_tokens} || "
                f"stop_reason = {response.stop_reason}"
            )
            
            
            if response.stop_reason != "end_turn":
                self.log_lines.append(f"{'api':<9}: answer discarded, stop_reason = {response.stop_reason}")
                self.csv_row["note"] = f"Answer discarded: {response.stop_reason}"
                return None

            text = next(b.text for b in response.content if b.type == "text")
            vlm_answer = json.loads(text)


        except Exception as e:
            timing_end = time.monotonic()

            self.csv_row["latency_s"] = round(timing_end - timing_start, 3)
            self.csv_row["note"] = f"API error: {e}"

            
            self.log_lines.append(f"{'api':<9}: ERROR calling {self.model_name}: {e}")
            self.log_lines.append(f"{'api':<9}: elapsed = {timing_end - timing_start:.2f}s")
            return None


        return vlm_answer
    
    def tick(self):

        # if no info, wait and return
        
        if self.latest_image is None or self.latest_scan is None or self.latest_odom is None or self.fx is None or self.cx is None:
            self.get_logger().info(
                "Waiting for image, scan, odometry and camera info...",
                throttle_duration_sec=2.0
            )
            return

        # if too many calls, stop calling
        if self.cap_reached:
            return

        # if we go past the max calls, set the flag true
        if self.call_counter >= self.max_calls:
            self.get_logger().info(f"Counter exceeded {self.max_calls}. No further processing.")
            self.cap_reached = True
            return 

        # if the last call time is too quick (i.e. before the call interval) (here we limit to every 1s)
        if self.last_call_time is not None and (time.monotonic() - self.last_call_time) < self.min_call_interval:
            return
        
        # we turned in a 360° and couldnt find the box 
        if self.search_failed: 
            return
        
        #we reached the box
        if self.goal_reached: 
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
        self.log_lines = [f"\n=============== call {self.call_counter}/{self.max_calls} ==============="]

        scan = self.latest_scan
        odom = self.latest_odom
        robot_x, robot_y, robot_yaw = self.odom_x, self.odom_y, self.odom_yaw

        # ages of scan, imafe, odom
        now_time   = self.get_clock().now().nanoseconds * 1e-9   # current time in seconds

        scan_age  = now_time - stamp_to_seconds(scan.header.stamp)
        image_age = now_time - stamp_to_seconds(image.header.stamp)
        odom_age  = now_time - stamp_to_seconds(odom.header.stamp)

        # Create a fresh CSV row for every call
        self.csv_row = {
            "call": self.call_counter,
            "wall_time": datetime.now().isoformat(timespec='milliseconds'),

            "image_stamp": stamp_to_seconds(image.header.stamp),
            "image_age"  : image_age,
            "odom_stamp" : stamp_to_seconds(odom.header.stamp),
            "odom_age"   : odom_age,
            "scan_stamp" : stamp_to_seconds(scan.header.stamp),
            "scan_age"   : scan_age, 

            "robot_x": robot_x,
            "robot_y": robot_y,
            "robot_yaw": robot_yaw,

            "note": "",
        }

        
        self.last_call_time = time.monotonic()

        # we need this 3 step thingy because we need the image as text
        # if it fails to convert we just return
        try:
            cv_image = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
            success, buffer = cv2.imencode('.jpg', cv_image)
            if not success:
                self.log_lines.append("image    : ERROR encoding image")
                self.csv_row["note"] = "Image encoding failed"
                self.compile_logs()
                return
            image_as_base64 = base64.b64encode(buffer).decode('utf-8')

            
        except Exception as e:
                    self.log_lines.append(f"image    : ERROR converting image: {e}")
                    self.csv_row["note"] = f"Image conversion failed: {e}"
                    self.compile_logs()
                    return

        self.last_img_stamp  = img_stamp
        self.last_scan_stamp = scan_stamp



        vlm_answer = self.call_vlm(image_as_base64)

        # if no reply, return
        if vlm_answer is None:
            self.compile_logs() 
            return
        
        # Record VLM answer
        self.csv_row["vlm_status"] = vlm_answer["status"]
        self.csv_row["reason"]     = vlm_answer["reason"]

        # Only the first waypoint (might expand to 3 later)
        if vlm_answer["waypoints"]:
            self.csv_row["u"] = vlm_answer["waypoints"][0]["u"]
            self.csv_row["v"] = vlm_answer["waypoints"][0]["v"]

        # log stuff
        self.log_lines.append(
            f"{'answer':<9}: status = {vlm_answer['status']} || "
            f"pixels = {[(p['u'], p['v']) for p in vlm_answer['waypoints']]}"
        )

        self.log_lines.append(
            f"{'reason':<9}: {vlm_answer['reason']}"
        )

        self.log_lines.append(
            f"{'pose':<9}: ({robot_x:.2f}, {robot_y:.2f}, {robot_yaw:.2f})"
        )

        # if we get incorrect answers for whatever reason, return
        if vlm_answer["status"] not in ("go", "search_left", "search_right", "arrived"):
            self.log_lines.append("Check: Invalid status")
            self.csv_row["note"] = "Invalid VLM status"
            self.compile_logs()
            return

        


        if vlm_answer["status"] == "go":

            # first check if number of waypoints is valid (between 1-3 inclusive)
            if len(vlm_answer["waypoints"]) > 3 or len(vlm_answer["waypoints"]) < 1:
                self.log_lines.append("Check: Invalid number of waypoints")
                self.csv_row["note"] = "Expected exactly one waypoint"
                self.compile_logs()
                return
            
            # then check if each one is valid (within the pixel bounds of the image 480 x 640)
            for pixel in vlm_answer["waypoints"]:
                if (pixel["u"] < 0) or (pixel["u"] > 639) or (pixel["v"] < 0) or (pixel["v"] > 479):
                    self.log_lines.append(f"Check: Coordinates out of range: ({pixel['u']}, {pixel['v']})")
                    self.csv_row["note"] = "Waypoint coordinates out of range"
                    self.compile_logs()
                    return

            self.last_u      = vlm_answer["waypoints"][0]["u"]
            

            waypoints_in_odom = []
            arrived_geometrically = False # need because VLM says arrived even though we can go closer

            # i here because even if we have many waypoints we check arrival with only the first
            for i, pixel in enumerate(vlm_answer["waypoints"], start=1):

                # for each pixel, we convert to odom point
                # we take only u because we dont need the vertical position, robot cant go up or down anyways
                point_in_odom, distance_to_waypoint = self.pixel_to_odom(pixel["u"], scan, robot_x, robot_y, robot_yaw)

                if point_in_odom is None:
                    self.log_lines.append("No valid waypoints") 
                    continue

                # if we are within the arrival tolerance of the wapyoint, we set the flag true
                # we only check the first waypoint, and drop any further ones
                if (distance_to_waypoint <= self.arrival_tolerance): 
                    if i == 1:
                        arrived_geometrically = True
                        self.log_lines.append("Geometric arrival achieved.")
                        break
                    else:
                        self.log_lines.append("waypoint dropped")
                        continue

                # we put it in the list
                waypoints_in_odom.append(point_in_odom)

            # if we arrive, log and continue (reset values and in the next call it stops)
            # elif waypoints_list empty, log and return
            # otherwise, we have a waypoint and didnt arrive, so we put a marker there (can see in RVIZ)
            if arrived_geometrically:
                waypoints_in_odom = []
                published_status = "arrived"
                self.goal_reached = True
                self.log_lines.append(f"Geometric arrival (<= {self.arrival_tolerance}m)")
                self.csv_row["note"] = f"Geometric arrival (<= {self.arrival_tolerance}m)"
                self.csv_row["published_status"] = published_status

            elif not waypoints_in_odom:
                self.log_lines.append("Check: No valid waypoints after conversion")
                if not self.csv_row["note"]:
                    self.csv_row["note"] = "No valid waypoints after conversion"
                self.compile_logs()
                return
            
            else:
                self.last_waypoint = waypoints_in_odom[0]
                self.last_waypoint_reached = False

                # we use the same id, so every next sphere (waypoint) replaces the previous one
                marker                    = Marker()
                marker.header.stamp       = image.header.stamp
                marker.header.frame_id    = 'odom'
                marker.ns                 = 'vlm'
                marker.id                 = 0 

                # make it a sphere and ADD (i.e. tell rviz to make or update a marker)
                marker.type               = Marker.SPHERE
                marker.action             = Marker.ADD
                
                # the waypint where we put the marker
                marker.pose.position      = waypoints_in_odom[0] # the waypoint is where the marker should be
                marker.pose.orientation.w = 1.0

                # sphere of diameter 15cm (i.e. fits in a 15cm x 15cm x 15cm box)
                marker.scale.x            = 0.15
                marker.scale.y            = 0.15
                marker.scale.z            = 0.15 

                # color and opacity (color.a)
                marker.color.r            = 0.87
                marker.color.g            = 0.96
                marker.color.b            = 0.55
                marker.color.a            = 1.0

                self.marker_publisher.publish(marker)
                published_status = "go"


                

            # on a go, we reset all values
            self.search_turn_total = 0.0
            self.search_failed = False
            self.locked_search_direction = None
            self.previous_search_yaw = None
            self.csv_row["published_status"] = published_status 

        elif (vlm_answer["status"] == "search_left") or (vlm_answer["status"] == "search_right"):


            # to check if we still need last waypoint
            keep_last_waypoint = False
            waypoints_in_odom = []
            waypoint_state_note = ""
            direction_note = ""

            if self.last_waypoint_reached:
                waypoint_state_note = "Last waypoint reached earlier (latched)"

            elif self.last_waypoint is not None:
                distance_to_waypoint = math.hypot(self.last_waypoint.x - robot_x, self.last_waypoint.y - robot_y)
                self.csv_row["distance_to_waypoint"] = distance_to_waypoint
                self.csv_row["wp_x"] = self.last_waypoint.x
                self.csv_row["wp_y"] = self.last_waypoint.y

                # if we didnt reach waypoint, drive towards it
                if distance_to_waypoint > self.waypoint_tolerance:
                    waypoints_in_odom = [self.last_waypoint]
                    published_status = "go"
                    keep_last_waypoint = True

                    # Reset search yaw tracking because we are not searching yet
                    self.previous_search_yaw = None
                    waypoint_state_note = "Kept last waypoint: not reached"
                    self.csv_row["note"] = "Kept last waypoint: not reached"


                    
                    self.log_lines.append(f"{'search':<9}: waypoint not reached "
                                        f"({distance_to_waypoint:.3f}m) || "
                                        f"continuing towards last waypoint")

                else:
                    self.last_waypoint_reached = True
                    waypoint_state_note = "Last waypoint reached now"
 
                    self.log_lines.append(f"{'search':<9}: last waypoint reached "
                                            f"({distance_to_waypoint:.3f}m) || starting search")
            else: 
                waypoint_state_note = "No previous waypoint; searching"

            # only if we reach last waypoint we search, or if no waypoint exists:
            if not keep_last_waypoint:
                
                # lock a search direction if there is non (at temp = 1, we get left and right random so it oscillates)
                if (self.locked_search_direction is None):
                    self.locked_search_direction = vlm_answer["status"]
                    direction_note = "Direction from VLM"
                else:
                    direction_note = "Direction from previously locked direction"

                if (self.last_u is not None):
                    if (self.last_u <= 213):
                        self.locked_search_direction = "search_left"
                        direction_note = "Direction from last u (left third)"

                    elif(self.last_u >= 426):
                        self.locked_search_direction = "search_right"
                        direction_note = "Direction from last u (right third)"

                    elif self.locked_search_direction is not None:
                        if direction_note == "Direction from VLM":
                            direction_note = "Direction from VLM (last u in centre)"
                        else:
                            direction_note = "Direction from previously locked direction (last u in centre)"
                    

                # its only none on first turn, since it hasnt turned yet
                # if it has value, we take the current yaw and compare to previous yaw, then add the difference to the running total
                if (self.previous_search_yaw is not None): 
                    yaw_now    = robot_yaw # current robot yaw not self.odom_yaw
                    yaw_prev   = self.previous_search_yaw
                    difference = yaw_now - yaw_prev
                    delta      = math.atan2(math.sin(difference), math.cos(difference))

                    self.search_turn_total += abs(delta)
                
                published_status = self.locked_search_direction    
                self.previous_search_yaw = robot_yaw 

                # if we get to 360° then we "give up". the actual stop happens on the next api call since thats when the flag is checked
                if (self.search_turn_total >= 2 * math.pi):
                    published_status = "not_found"
                    self.search_failed = True

                self.csv_row["turned_deg"] = math.degrees(self.search_turn_total)
                self.log_lines.append(f"{'search':<9}: vlm_status = {vlm_answer['status']} || published_locked_status = {published_status} || total_turned = {math.degrees(self.search_turn_total):.0f}°")

                self.csv_row["note"] = "; ".join( note for note in (waypoint_state_note, direction_note) if note)
            self.csv_row["published_status"] = published_status

        else : # i.e. when status is "arrived"
            waypoints_in_odom = []
            point_in_odom, distance_to_waypoint = self.pixel_to_odom(self.cx, scan, robot_x, robot_y, robot_yaw)
            if (point_in_odom is not None) and (distance_to_waypoint <= self.arrival_tolerance):
                waypoints_in_odom = []
                published_status = "arrived"
                self.goal_reached = True
                self.log_lines.append(f"Geometric arrival (<= {self.arrival_tolerance}m)")
                self.csv_row["note"] = f"Geometric arrival (<= {self.arrival_tolerance}m)"
                self.csv_row["published_status"] = published_status
            else:
                published_status = ""
                self.log_lines.append("VLM said arrived, ignored (arrival is geometric)")
                self.csv_row["note"] = "VLM said arrived, ignored (arrival is geometric)"
                self.csv_row["published_status"] = published_status
                self.compile_logs()
                return


        # building the message
        msg                 = VlmWaypoints()
        msg.header.stamp    = image.header.stamp   # capture time
        msg.header.frame_id = 'odom'
        msg.status          = published_status
        msg.waypoints       = waypoints_in_odom
        msg.reason          = vlm_answer["reason"]      
        self.waypoint_publisher.publish(msg)
        self.compile_logs()


    def pixel_to_odom(self, u, scan, x, y, yaw):

        # find the angle where the waypoint is (i.e. how to to turn basically ish)
        # then convert it to which beam(s) are pointing there
        theta = -math.atan((u - self.cx) / self.fx)

        # can land in the middle of two beams
        # if not then upper and lower are same
        beam_index_float = ((theta - scan.angle_min) / scan.angle_increment)

        beam_index_lower = math.floor(beam_index_float)
        beam_index_upper = math.ceil(beam_index_float)

        # CSV: camera angle and corresponding LiDAR beams
        self.csv_row["theta"]            = theta
        self.csv_row["beam_index_lower"] = beam_index_lower
        self.csv_row["beam_index_upper"] = beam_index_upper

        # if indices not in range return none for point and distance
        if not (0 <= beam_index_lower < len(scan.ranges) and 0 <= beam_index_upper < len(scan.ranges)):
            self.log_lines.append(f"geometry : invalid beam indices ({beam_index_lower}, {beam_index_upper})")
            self.csv_row["note"] = "Invalid LiDAR beam indices"
            return None, None

        # Read both LiDAR measurements
        # in ROS ranges is the measurement of LiDAR. 
        lower_range = scan.ranges[beam_index_lower]
        upper_range = scan.ranges[beam_index_upper]

        self.csv_row["range_lower"] = lower_range
        self.csv_row["range_upper"] = upper_range

        # store the ranges that arent infinite or nan
        # not necessarily to the goal (maybe it hits chair or wall or smth) so its not valid_range_to_goal
        valid_ranges = [beam_range for beam_range in (lower_range, upper_range) if not (math.isinf(beam_range) or math.isnan(beam_range))]

        # we set the distance to the waypoint as max step if no valid range (i.e. lidar hits nothing) (i.e. we are too far from anything)
        # else we set the distance to waypoint as the samller of the max_waypoint_distance and the range - waypoint_to_goal_margin 
        # (since waypoint is waypoint_to_goal_margin away from target)
        if not valid_ranges:
            distance_to_waypoint = self.max_waypoint_distance
        else:   
            distance_to_waypoint = min(self.max_waypoint_distance, min(valid_ranges) - self.waypoint_to_goal_margin + self.lidar_offset_x)
            

    
        # CSV: calculated distance
        self.csv_row["distance_to_waypoint"] = distance_to_waypoint

        # waypoint:
        waypoint_x = x + distance_to_waypoint * math.cos(yaw + theta)
        waypoint_y = y + distance_to_waypoint * math.sin(yaw + theta)

        # CSV: calculated waypoint coordinates
        self.csv_row["wp_x"] = waypoint_x
        self.csv_row["wp_y"] = waypoint_y

        self.log_lines.append(
            f"{'geometry':<9}: theta = {theta:.4f} || "
            f"beams = ({beam_index_lower}, {beam_index_upper}) ||"
            f"ranges = ({lower_range:.3f}, {upper_range:.3f}) ||"
            f"distance = {distance_to_waypoint:.3f}"
        )

        self.log_lines.append(
            f"{'waypoint':<9}: ({waypoint_x:.3f}, {waypoint_y:.3f})")

        
        return Point(x = waypoint_x, y = waypoint_y, z = 0.0), distance_to_waypoint

    def compile_logs(self):
        # logic here is as follows:
        # every log appends to a list called log_lines; the output is a neatly arranged block of info
        # at the end of the code (any place where it would stop that call basically), we call compile_logs
        # this function joins everything with "\n" and actually prints it to the terminal
        # then it resets the block for the next api call

        if not hasattr(self, "log_lines") or not self.log_lines:
            return

        # i want the ==== to be blue, so that seperation of blocks is more clear. also made the start on blue
        BLUE = "\033[94m"
        RESET = "\033[0m"

        call_number = self.call_counter

        self.log_lines.append(f"{BLUE}=============== end call {call_number} ==============={RESET}")

        self.log_lines[0] = f"{BLUE}{self.log_lines[0]}{RESET}"

        self.get_logger().info("\n".join(self.log_lines))

        # Write this call's data to CSV
        if hasattr(self, "csv_row") and self.csv_row is not None:
            self.csv_writer.writerow(self.csv_row)
            self.csv_file.flush()
            self.csv_row = None

        self.log_lines = []

        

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