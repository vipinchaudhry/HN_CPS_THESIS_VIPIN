import rclpy
from rclpy.node import Node
import math
from nav_msgs.msg import Odometry  # Import Odometry message
from sensor_msgs.msg import LaserScan # Import LaserScan message
from vlm_interfaces.msg import VlmWaypoints
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import Twist
import time
import csv, os
from datetime import datetime
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point

FIELDS = [
    "wall_time", "odom_stamp",
    "mode",                       # stop / hold / search_left / search_right / dwa / no_candidate
    "robot_x", "robot_y", "robot_yaw", "odom_v", "odom_w",
    "waypoint_x", "waypoint_y", "distance_to_waypoint",
    "start_clearance", "collision_limit",
    "best_v", "best_w", "best_score",
    "n_valid",                    # how many candidates were collision-free
    "n_memory",                   # len(self.obstacle_memory)
    "dwa_ms",
]


class DwaNode(Node):
    def __init__(self):
        super().__init__('dwa_node')


        ###################################### CSV Logging Directory #######################################################        
        self.declare_parameter('log_dir', '~/dwa_logs')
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

        ####################################################################################################################
        ############################################ PARAMETERS ############################################################        

        self.declare_parameter('max_v', 0.1)    # max velocity
        self.declare_parameter('max_w', 0.5)    # max angular velocity
        self.declare_parameter('acc_v', 0.5)        
        self.declare_parameter('acc_w', 2.0)    
        self.declare_parameter('w_search', 0.3) # not DWA, its fixed turning speed when VLM says search_left/right
        self.declare_parameter('lidar_offset_x', -0.064)
        self.declare_parameter('clearance_buffer', 0.015)
        
        self.declare_parameter('v_samples', 6)             # v x w (=126) pairs, w odd so that w=0 (straight) is always an option
        self.declare_parameter('w_samples', 21)            
        self.declare_parameter('sim_time', 5.0)            # dwa simulates each pair for sim_time seconds
        self.declare_parameter('robot_radius', 0.27)       
        self.declare_parameter('waypoint_tolerance', 0.05) # within 0.05m of waypoint -> stop

        self.declare_parameter('weight_of_goal', 1.0)    
        self.declare_parameter('weight_of_clearance', 0.5)
        self.declare_parameter('weight_of_velocity', 0.1) 
        self.declare_parameter('weight_of_heading', 0.0)

        self.declare_parameter('memory_time',  30.0)
        self.declare_parameter('memory_cell', 0.05)
        self.declare_parameter('memory_range', 1.3)

        self.max_v               = self.get_parameter('max_v').get_parameter_value().double_value
        self.max_w               = self.get_parameter('max_w').get_parameter_value().double_value
        self.acc_v               = self.get_parameter('acc_v').get_parameter_value().double_value
        self.acc_w               = self.get_parameter('acc_w').get_parameter_value().double_value
        self.w_search            = self.get_parameter('w_search').get_parameter_value().double_value
        self.lidar_offset_x      = self.get_parameter('lidar_offset_x').get_parameter_value().double_value
        self.clearance_buffer    = self.get_parameter('clearance_buffer').get_parameter_value().double_value

        self.v_samples           = self.get_parameter('v_samples').get_parameter_value().integer_value
        self.w_samples           = self.get_parameter('w_samples').get_parameter_value().integer_value
        self.sim_time            = self.get_parameter('sim_time').get_parameter_value().double_value
        self.robot_radius        = self.get_parameter('robot_radius').get_parameter_value().double_value
        self.waypoint_tolerance  = self.get_parameter('waypoint_tolerance').get_parameter_value().double_value
        
        self.weight_of_goal      = self.get_parameter('weight_of_goal').get_parameter_value().double_value
        self.weight_of_clearance = self.get_parameter('weight_of_clearance').get_parameter_value().double_value
        self.weight_of_velocity  = self.get_parameter('weight_of_velocity').get_parameter_value().double_value
        self.weight_of_heading   = self.get_parameter('weight_of_heading').get_parameter_value().double_value

        self.memory_time         = self.get_parameter('memory_time').get_parameter_value().double_value
        self.memory_cell         = self.get_parameter('memory_cell').get_parameter_value().double_value
        self.memory_range        = self.get_parameter('memory_range').get_parameter_value().double_value

        ####################################################################################################################


        self.obstacle_memory = {}
        self.last_scan_stamp = None

        
        # never tun this with TRUE while safetynode is running; otherwise we get two nodes commanding the robot
        self.declare_parameter('direct_cmd_vel', False)
        self.direct_cmd_vel = self.get_parameter('direct_cmd_vel').get_parameter_value().bool_value
        self.get_logger().info(f"direct_cmd_vel = {self.direct_cmd_vel}")

        self.latest_vlm_msg = None
        self.latest_odom    = None 
        self.latest_scan    = None 

        ########################### PUBLISHERS AND SUBSCRIPTIONS ################################
        self.plan_publisher       = self.create_publisher(Float64MultiArray, '/parsed_plan', 10)
        self.cmd_vel_publisher    = self.create_publisher(Twist, '/cmd_vel', 10)
        self.dwa_marker_publisher = self.create_publisher(Marker, '/dwa_markers', 10) 

        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.create_subscription(VlmWaypoints, '/vlm_waypoints', self.vlm_callback, 10)
        #########################################################################################

        self.dt = 0.1
        self.create_timer(self.dt, self.tick)

    
    # for each subcription, do a callback
    def scan_callback(self, msg):
        self.latest_scan = msg

    def vlm_callback(self, msg):
        self.latest_vlm_msg = msg

    def odom_callback(self, msg):
        self.latest_odom = msg

        self.odom_x = msg.pose.pose.position.x
        self.odom_y = msg.pose.pose.position.y

        self.odom_v = msg.twist.twist.linear.x
        self.odom_w = msg.twist.twist.angular.z

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.odom_yaw = math.atan2(siny_cosp, cosy_cosp)

    def publish_plan(self, v, w):
        msg = Float64MultiArray()
        msg.data = [float(v), float(w)] * 3
        self.plan_publisher.publish(msg)

        if self.direct_cmd_vel: 
            twist = Twist()
            twist.linear.x = float(v)
            twist.angular.z = float(w)
            self.cmd_vel_publisher.publish(twist)

    # DWA notes obstacles as points, so we take all lidar hits and store them as points in the array
    # if invalid we just continue
    def lidar_scan_to_obstacle_points(self, scan):
        points = []
        for i, range_beam_i in enumerate(scan.ranges):
            if math.isinf(range_beam_i) or math.isnan(range_beam_i) or (range_beam_i < scan.range_min) or (range_beam_i > scan.range_max):
                continue

            angle_beam_i = scan.angle_min + i * scan.angle_increment
            x_beam_i = range_beam_i * math.cos(angle_beam_i) + self.lidar_offset_x
            y_beam_i = range_beam_i * math.sin(angle_beam_i)

            points.append((x_beam_i, y_beam_i)) # do as tuple so we can easily tell the points
            
        return points

    # the waypoint is in odom, but obstacle points in robot frame. change waypoint to robot frame
    # e.g robot position = (3,2), yaw = 0, waypoint = (5,2)
    # function returns (2,0) i.e. waypoint is straight ahead
    # if yaw was 90 degrees, it would return (0,-2), i.e. waypoint is 2m to the right. (remember +yaw means left turning)
    # wrt : "with respect to"
    def goal_wrt_robot(self, waypoint_x, waypoint_y):

        # difference between robots current point and the waypoint
        # rotate it by the current yaw and then return the waypoint relative to the robot

        distance_to_goal_x = waypoint_x - self.odom_x
        distance_to_goal_y = waypoint_y - self.odom_y

        goal_x = math.cos(self.odom_yaw)*distance_to_goal_x + math.sin(self.odom_yaw)*distance_to_goal_y
        goal_y = math.cos(self.odom_yaw)*distance_to_goal_y - math.sin(self.odom_yaw)*distance_to_goal_x
    
        return goal_x, goal_y

    def obstacles_from_robot_to_odom(self, robot_x, robot_y):
        obstacle_x_in_odom = self.odom_x + math.cos(self.odom_yaw)*robot_x - math.sin(self.odom_yaw)*robot_y
        obstacle_y_in_odom = self.odom_y + math.sin(self.odom_yaw)*robot_x + math.cos(self.odom_yaw)*robot_y

        return obstacle_x_in_odom, obstacle_y_in_odom
    

    # the lowest and highest velocities it can reach from its current (self.odom_) velocity
    # i.e what is possible within the next self.dt time (in our case, its 0.1 which is also how often we do a cycle)
    def dynamic_window(self):
        v_now = min(max(self.odom_v, 0.0), self.max_v)
        w_now = min(max(self.odom_w, -self.max_w), self.max_w)

        v_low  = max(0.0        , v_now - self.acc_v * self.dt)
        v_high = min(self.max_v , v_now + self.acc_v * self.dt)

        w_low  = max(-self.max_w, w_now - self.acc_w * self.dt)
        w_high = min(self.max_w , w_now + self.acc_w * self.dt)


        return v_low, v_high, w_low, w_high


    # simulates the robots movement along the velocities
    # returns the ENTIRE TRAJECTORY, not just the final position
    # important because then we can check collisions along the whole trajectory
    def simulate_trajectory(self, v, w):
        x = y = theta = 0.0

        trajectory = []

        repeat_this_many_times = int(self.sim_time/self.dt)

        for _ in range(repeat_this_many_times):
            theta += w * self.dt
            x     += v * math.cos(theta) * self.dt
            y     += v * math.sin(theta) * self.dt

            trajectory.append((x, y, theta))

        return trajectory

    
    def score(self, trajectory, points, goal, v, collision_limit):
        clearance = float('inf')

        for trajectory_x, trajectory_y, _ in trajectory: # we dont use theta here, but trajectory still has it so _
            for point_x, point_y in points:
                d = math.hypot(trajectory_x - point_x, trajectory_y - point_y)
                if d < collision_limit:
                    return None             
                clearance = min(clearance, d)

        clearance = min(clearance, 1.0)

        final_x, final_y, final_theta = trajectory[-1] # final are the last points in trajectory

        angle_to_goal = math.atan2(goal[1] - final_y, goal[0] - final_x)
        heading_error = abs(math.atan2(math.sin(angle_to_goal - final_theta), math.cos(angle_to_goal - final_theta)))


        distance_to_goal = math.hypot(final_x-goal[0], final_y - goal[1])

        score = (-self.weight_of_goal     * distance_to_goal + 
                 self.weight_of_clearance * clearance        + 
                 self.weight_of_velocity  * v                -
                 self.weight_of_heading   * heading_error)

        
        return score

    def update_obstacle_memory(self):
        scan_stamp = (self.latest_scan.header.stamp.sec, self.latest_scan.header.stamp.nanosec)
        now = time.monotonic()

        # if the stamp is not the same we update the stamp
        if scan_stamp != self.last_scan_stamp: 
            self.last_scan_stamp = scan_stamp

            # loop through the points, and pair them by x,y to make a key. then store it as x,y :  x,y,time. 
            for lidar_point_x, lidar_point_y in self.lidar_scan_to_obstacle_points(self.latest_scan):
                obstacle_x_in_odom, obstacle_y_in_odom = self.obstacles_from_robot_to_odom(lidar_point_x, lidar_point_y)

                obstacle_key = (
                    round(obstacle_x_in_odom / self.memory_cell), 
                    round(obstacle_y_in_odom / self.memory_cell)
                )

                self.obstacle_memory[obstacle_key] = (
                    obstacle_x_in_odom, obstacle_y_in_odom, now
                )

        # we keep the points that are young enough or close enough
        # i.e. discard the ones >5sec or further than self.memory_range
        self.obstacle_memory = {
            key: (x,y,t)
            for key, (x,y,t) in self.obstacle_memory.items()
            if now - t <= self.memory_time
            and math.hypot(x - self.odom_x, y - self.odom_y) <= self.memory_range
            }   

    def memory_points_to_robot_frame(self):
        points_in_robot_frame = []

        # convert the obstacles from odom to robot frame        
        for x,y,t in self.obstacle_memory.values():
            point_x_in_robot_frame, point_y_in_robot_frame = self.goal_wrt_robot(x,y)

            # Only keep obstacles within the local planning range
            if math.hypot(point_x_in_robot_frame, point_y_in_robot_frame) <= self.memory_range:
                points_in_robot_frame.append((point_x_in_robot_frame, point_y_in_robot_frame))

        return points_in_robot_frame
    
    
    def tick(self):
        dwa_info_dict = {
            "odom_stamp": "",
            "mode": "stop",
            "robot_x": getattr(self, "odom_x", ""),
            "robot_y": getattr(self, "odom_y", ""),
            "robot_yaw": getattr(self, "odom_yaw", ""),
            "odom_v": getattr(self, "odom_v", ""),
            "odom_w": getattr(self, "odom_w", ""),
            "waypoint_x": "",
            "waypoint_y": "",
            "distance_to_waypoint": "",
            "start_clearance": "",
            "collision_limit": "",
            "best_v": "",
            "best_w": "",
            "best_score": "",
            "n_valid": "",
            "n_memory": len(self.obstacle_memory),
            "dwa_ms": "",
        }

        if self.latest_odom is not None:
            stamp = self.latest_odom.header.stamp
            dwa_info_dict["odom_stamp"] = f"{stamp.sec}.{stamp.nanosec:09d}"
        
        # if empty we return
        if (self.latest_odom is None) or (self.latest_vlm_msg is None) or (self.latest_scan is None):
            self.publish_plan(0.0, 0.0)
            self.log_tick(dwa_info_dict)
            return


        self.update_obstacle_memory()
        obstacle_points = self.memory_points_to_robot_frame()

        start_clearance = min((math.hypot(px, py) for px, py in obstacle_points), default=float('inf'))
        collision_limit = min(self.robot_radius + self.clearance_buffer, start_clearance)
        dwa_info_dict["start_clearance"] = start_clearance
        dwa_info_dict["collision_limit"] = collision_limit


        dwa_info_dict["n_memory"] = len(self.obstacle_memory)

        vlm_status = self.latest_vlm_msg.status
        
        if (vlm_status == "search_left"):
            dwa_info_dict["mode"] = "search_left"
            self.publish_plan(0.0, self.w_search)
            self.log_tick(dwa_info_dict)

        elif (vlm_status == "search_right"):
            dwa_info_dict["mode"] = "search_right"
            self.publish_plan(0.0, -self.w_search)
            self.log_tick(dwa_info_dict)
        
        elif (vlm_status== "go"):
            # if waypoints are empty
            if (not self.latest_vlm_msg.waypoints):
                dwa_info_dict["mode"] = "hold"
                self.publish_plan(0.0, 0.0)
                self.log_tick(dwa_info_dict)
                return

            waypoint   = self.latest_vlm_msg.waypoints[0]
            waypoint_x = waypoint.x
            waypoint_y = waypoint.y

            # now see if distance is <= waypoint tolerance. if it is, stop. otherwise actions
            distance_to_waypoint = math.hypot(waypoint_x - self.odom_x, waypoint_y - self.odom_y)

            dwa_info_dict["waypoint_x"] = waypoint_x
            dwa_info_dict["waypoint_y"] = waypoint_y
            dwa_info_dict["distance_to_waypoint"] = distance_to_waypoint


            if distance_to_waypoint <= self.waypoint_tolerance:
                dwa_info_dict["mode"] = "hold"
                self.publish_plan(0.0, 0.0)
                self.log_tick(dwa_info_dict)
                return
            
            else: 
            ##################################################################################################################
            # actual DWA implemented here
                t0 = time.monotonic()

                goal = self.goal_wrt_robot(waypoint_x, waypoint_y)

                v_low, v_high, w_low, w_high = self.dynamic_window()

                # we have v_samples, w_samples number of seperations (look at params at the top)
                # we split the highest and lowest velocity from dynamic_window function into (that many candidates - 1) steps
                # e.g if we have v_low = 0.02, v_high = 0.07, the array is [0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
                velocity_candidates = []
                for i in range(self.v_samples):
                    v_cand = v_low + i * (v_high - v_low) / (self.v_samples - 1)
                    velocity_candidates.append(v_cand)

                # same logic here
                w_velocity_candidates = []
                for i in range(self.w_samples):
                    w_cand = w_low + i * (w_high - w_low) / (self.w_samples - 1)
                    w_velocity_candidates.append(w_cand)                    


                # initialize the score and final best values
                best_score      = float('-inf')
                best_v          = None
                best_w          = None
                best_trajectory = None
                n_valid         = 0

                # loop through each pair (v x w), compute score and update best score, best_v, best_w
                for v in velocity_candidates:
                    for w in w_velocity_candidates:

                        trajectory = self.simulate_trajectory(v,w)

                        candidate_score = self.score(trajectory, obstacle_points, goal, v, collision_limit)

                        if candidate_score is None: continue

                        n_valid += 1

                        if candidate_score > best_score:
                            best_score = candidate_score
                            best_v = v
                            best_w = w
                            best_trajectory = trajectory

                dwa_ms = 1000 * (time.monotonic() - t0)

                dwa_info_dict["n_valid"] = n_valid
                dwa_info_dict["dwa_ms"]  = dwa_ms

                # if we dont have one, then we stop, otherwise publish
                # i.e. all collide
                if best_v is None:
                    dwa_info_dict["mode"] = "no_candidate" 
                    self.publish_plan(0.0, 0.0)
                    self.get_logger().warn(f"no collision-free candidate, mem={len(self.obstacle_memory)}", throttle_duration_sec=0.5)
                    self.log_tick(dwa_info_dict)
                    return

                # if valid candiate found
                dwa_info_dict["mode"]       = "dwa"
                dwa_info_dict["best_v"]     = best_v
                dwa_info_dict["best_w"]     = best_w
                dwa_info_dict["best_score"] = best_score

                self.get_logger().info(
                    f"best v={best_v:.3f} w={best_w:.3f} score={best_score:.3f} "
                    f"mem={len(self.obstacle_memory)} valid={n_valid} ms={dwa_ms:.0f}",
                    throttle_duration_sec=0.5
                    )

                self.publish_dwa_markers(best_trajectory)
                self.publish_plan(best_v, best_w)
                self.log_tick(dwa_info_dict)

                return

        else: # arrived or not_found, we just sit still
            dwa_info_dict["mode"] = "stop"
            self.publish_plan(0.0, 0.0)
            self.log_tick(dwa_info_dict)
            return

        return

    def log_tick(self, dwa_info_dict):
        dwa_info_dict["wall_time"] = datetime.now().isoformat(timespec='milliseconds')
        self.csv_writer.writerow(dwa_info_dict)
        self.csv_file.flush()

    def publish_dwa_markers(self, trajectory):
        stamp = self.get_clock().now().to_msg()

        # Chosen DWA trajectory (blue)
        marker = Marker()
        marker.header.frame_id = 'odom'
        marker.header.stamp = stamp
        marker.ns = 'dwa'
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.02
        marker.color.b = 1.0
        marker.color.a = 1.0    

        odom_points = []

        for x_robot, y_robot, _ in trajectory:
            x_odom, y_odom = self.obstacles_from_robot_to_odom(x_robot, y_robot)
            odom_points.append(
                Point(x=float(x_odom), y=float(y_odom), z=0.0)
            )

        marker.points = odom_points
        self.dwa_marker_publisher.publish(marker)

        # Remembered obstacle points (red)
        memory_marker = Marker()
        memory_marker.header.frame_id = 'odom'
        memory_marker.header.stamp = stamp
        memory_marker.ns = 'obstacle_memory'
        memory_marker.id = 1
        memory_marker.type = Marker.POINTS
        memory_marker.action = Marker.ADD
        memory_marker.pose.orientation.w = 1.0
        memory_marker.scale.x = 0.05
        memory_marker.scale.y = 0.05
        memory_marker.color.r = 1.0
        memory_marker.color.a = 1.0

        memory_marker.points = [
            Point(x=float(x), y=float(y), z=0.0)
            for x, y, t in self.obstacle_memory.values()
        ]

        self.dwa_marker_publisher.publish(memory_marker)

def main(args=None):

    rclpy.init(args=args)
    node = DwaNode()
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