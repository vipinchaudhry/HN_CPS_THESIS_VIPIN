#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
from collections import deque
import numpy as np
import time
from pyzonotope.Zonotope import Zonotope
from vlm_robot_controller.safety_layer import SafetyLayer
from std_msgs.msg import Float64MultiArray
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import openai
from custom_msgs.srv import ChatPrompt
from rosgraph_msgs.msg import Clock
from rclpy.qos import QoSProfile, ReliabilityPolicy


class DataLoggerNode(Node):
    def __init__(self):
        super().__init__('data_logger')
        self.cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        # Subscriptions
        self.scan_subscription = self.create_subscription(
            LaserScan, '/scan', self.laser_scan_callback, 10
        )
        self.cmd_vel_subscription = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_vel_callback, 10
        )
        self.odom_subscription = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10
        )
        self.subscription = self.create_subscription(
            Float64MultiArray,
            "/parsed_plan",
            self.parsed_plan_callback,
            10
        )

        clock_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.clock_subscription = self.create_subscription(Clock, '/clock', self.clock_callback, clock_qos)


        self.parsed_plan = None  # Store received plan
        self.old_safe_plan = np.zeros((3, 2))  # Assuming 10-step plan with [linear, angular] values


        # Variables
        self.linear_x = 0.0
        self.angular_z = 0.0
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0

        # LOGGING
        self.last_scan_receive_time = None
        self.last_scan_stamp_ns     = None

        self.last_odom_receive_time = None
        self.last_odom_stamp_ns     = None

        self.last_plan_receive_time    = None
        self.last_cmd_vel_receive_time = None

        self.last_clock_ns = None

        self.last_diagnostic_log_time = time.monotonic() # print once a second




        self.ranges_buffer = deque(maxlen=100)
        self.Lidar_readings = np.zeros((37,))  # 18 lidar readings
        self.time = 0.0  # 18 lidar readings
        self.counter_LLM = 0.0
        self.Duration_LLM = 0.0
        self.counter_Reachability = 0.0
        self.Duration_Reachability = 0.0

        self.X_0T = np.zeros((3, 100))  # 3 rows: [x, y, yaw]
        

        # Timer to log data (4Hz)
        self.timer = self.create_timer(0.01, self.timer_callback)
        #self.get_logger().info('Data Logger Node (Python) started.')
        self.safety_layer = SafetyLayer()
                # Initialize the figure and axis
        self.fig, self.ax = plt.subplots()
        plt.ion()  # Turn on interactive mode
        plt.show()

    def parsed_plan_callback(self, msg):
        self.last_plan_receive_time = time.monotonic()
        """Store received plan as a 2D matrix."""
        array_length = len(msg.data)
        num_cols = 2  # Assuming two columns: [linear.x, angular.z]
        num_rows = array_length // num_cols

        self.parsed_plan = np.array(msg.data).reshape(num_rows, num_cols)
        #self.get_logger().info(f"Received Parsed Plan:\n{self.parsed_plan}")

    
    def laser_scan_callback(self, msg):
        self.last_scan_receive_time = time.monotonic()
        self.last_scan_stamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        # Filter and store valid LiDAR range values
        self.Lidar_readings = np.array(msg.ranges)

        for i in range(len(self.Lidar_readings)):
                if self.Lidar_readings[i] == float('Inf'):
                    self.Lidar_readings[i] = 3.5  # Replace infinite readings with 3.5
                elif np.isnan(self.Lidar_readings[i]):
                    self.Lidar_readings[i] = 0.0001  # Replace NaN values with 0

        #self.get_logger().info(f"Filtered LiDAR readings: {self.Lidar_readings}")


    def cmd_vel_callback(self, msg):
        self.last_cmd_vel_receive_time = time.monotonic()
        self.linear_x = msg.linear.x
        self.angular_z = msg.angular.z

    def odom_callback(self, msg):
        self.last_odom_receive_time = time.monotonic()
        self.last_odom_stamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )


        self.x_pos = msg.pose.pose.position.x
        self.y_pos = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)

        # Update X_0T with the latest position and orientation
        self.X_0T[0, :-1] = self.X_0T[0, 1:]  # Shift old values
        self.X_0T[1, :-1] = self.X_0T[1, 1:]
        self.X_0T[2, :-1] = self.X_0T[2, 1:]
        self.X_0T[:, -1] = [self.x_pos, self.y_pos, self.yaw]
     
    def timer_callback(self):
        msg = Twist()

        # Get the latest state and Lidar readings
        latest_x_0t = self.X_0T[:, -1].reshape(-1, 1)  
        yaw2 = float(latest_x_0t[2])
        x = float(latest_x_0t[0])
        y = float(latest_x_0t[1])
        R0 = Zonotope(np.array([x,y,np.cos(yaw2),np.sin(yaw2)]).reshape(4,1), np.diag([0.25, 0.25, 0.01,0.01]))


        # Calculate data ages
        scan_age         = self.get_message_age(self.last_scan_stamp_ns)
        scan_receive_age = self.get_data_age(self.last_scan_receive_time)

        odom_age         = self.get_message_age(self.last_odom_stamp_ns)
        odom_receive_age = self.get_data_age(self.last_odom_receive_time)

        plan_receive_age    = self.get_data_age(self.last_plan_receive_time)
        cmd_vel_receive_age = self.get_data_age(self.last_cmd_vel_receive_time)

        # Log once per second
        now = time.monotonic()

        if now - self.last_diagnostic_log_time >= 1.0:

            self.get_logger().info(
                f"\n"
                f"========== DATA FRESHNESS ==========\n"
                f"SCAN:\n"
                f"  Message age: {self.format_age(scan_age)}\n"
                f"  Receive age: {self.format_age(scan_receive_age)}\n"
                f"  Number of readings: {len(self.Lidar_readings)}\n"
                f"\n"
                f"ODOM:\n"
                f"  Message age: {self.format_age(odom_age)}\n"
                f"  Receive age: {self.format_age(odom_receive_age)}\n"
                f"  Position: ({self.x_pos:.3f}, {self.y_pos:.3f})\n"
                f"  Yaw: {math.degrees(self.yaw):.1f} deg\n"
                f"\n"
                f"PARSED PLAN:\n"
                f"  Receive age: {self.format_age(plan_receive_age)}\n"
                f"\n"
                f"CMD_VEL:\n"
                f"  Receive age: {self.format_age(cmd_vel_receive_age)}\n"
                f"===================================="
            )

            self.last_diagnostic_log_time = now
        
        if self.parsed_plan is None:
            self.get_logger().warn("No parsed plan received yet.")
            return

        if self.parsed_plan is not None:
            plan = self.parsed_plan
            time_LLM = time.time()

            Duration_LLM = time_LLM - self.time
            self.time  = time_LLM
            
            self.counter_LLM = self.counter_LLM + 1
            self.Duration_LLM = self.Duration_LLM + Duration_LLM
            Duration_LLM_Ave = self.Duration_LLM/self.counter_LLM
            print(f"Duration_LLM:{Duration_LLM_Ave}")



        else:
            plan = self.old_safe_plan




        current_position = np.array([latest_x_0t[0], latest_x_0t[1]], dtype=np.float64).reshape(2, 1) 
        # Motion plan
        """
        plan = np.array([
            [.5, 0.],
            [.5, 0.],
            [.5, 0.],



        ])
                """








        start_time_Reachability = time.time()

        # Enforce safety
        Reachable_Set_NL, obstacles, safety_check, plan_safe,GPT_Safety_Flag = self.safety_layer.enforce_safety_nonlinear(R0,plan,self.Lidar_readings, -yaw2,current_position)
        #Reachable_Set_NL, obstacles, plan_safe = self.safety_layer.enforce_unsafe_nonlinear(R0,plan,self.Lidar_readings, -yaw2,current_position)
        stop_time_Reachability = time.time()
        Duration_Reachability = stop_time_Reachability - start_time_Reachability

        scan_age_str = (
            f"{scan_age:.2f}s" if scan_age is not None else "N/A"
        )

        odom_age_str = (
            f"{odom_age:.2f}s" if odom_age is not None else "N/A"
        )

        self.get_logger().info(
            f"AGES scan={scan_age_str} "
            f"odom={odom_age_str} "
            f"yaw={math.degrees(self.yaw):.1f} "
            f"| safe={safety_check} "
            f"| reachability={Duration_Reachability:.4f}s"
        )

        # Update counters
        self.counter_Reachability += 1
        self.Duration_Reachability += Duration_Reachability
        Duration_Reachability_Ave = self.Duration_Reachability / self.counter_Reachability

        self.get_logger().info(
            f"REACHABILITY: "
            f"Current={Duration_Reachability:.4f}s | "
            f"Average={Duration_Reachability_Ave:.4f}s | "
            f"Safe={safety_check} | "
            f"GPT_Safety_Flag={GPT_Safety_Flag}"
        )
        #print(safety_check)

        plan_safe[0, 0] = np.clip(plan_safe[0, 0], 0, 0.1)

        msg.linear.x = plan_safe[0,0]
        msg.angular.z = plan_safe[0,1]
        self.cmd_vel_pub.publish(msg)

        self.old_safe_plan = plan_safe
        #print(plan_safe)
        # Clear the previous plot but keep the figure
        self.ax.cla()

        # Function to apply the coordinate transformation (90-degree counterclockwise)
        def rotate_coordinates(coords):
            return np.array([coords[1], -coords[0]])

        # Plot the obstacles
        for i in range(len(obstacles)):
            # Define the Zonotope object X0
            dim_x = 2  # assuming a 2D Zonotope
            center = obstacles[i].center()  # Center of the Zonotope
            generators = obstacles[i].generators()  # Generators of the Zonotope

            # Apply rotation to center and generators
            rotated_center = rotate_coordinates(center)
            rotated_generators = np.array([rotate_coordinates(gen) for gen in generators.T]).T

            X0 = Zonotope(rotated_center.reshape(2, 1), rotated_generators)  # Create the rotated Zonotope

            # Get the polygon of the rotated Zonotope
            polygon_vertices = X0.polygon()

            # Set different edge weights
            weight = 1 + i * 0.5  # Example: Increase line thickness for each obstacle

            # Create the polygon object
            polygon_patch = Polygon(
                polygon_vertices.T, closed=True,
                facecolor='none', edgecolor='red', lw=weight, alpha=1.0, linestyle='-'
            )

            # Add the Polygon patch to the plot
            self.ax.add_patch(polygon_patch)

        # Plot reachable set
        num_sets = len(Reachable_Set_NL)

        for i in range(len(Reachable_Set_NL)):
            X00 = Reachable_Set_NL[i]
            center_2D = np.array(X00.center())
            generators_2D = np.array(X00.generators())

            # Apply rotation to center and generators
            rotated_center = rotate_coordinates(center_2D[:2])
            rotated_generators = np.array([rotate_coordinates(gen) for gen in generators_2D.T]).T

            reachability_state_2D = Zonotope(rotated_center.reshape(2, 1), rotated_generators)

            # Get the polygon vertices
            polygon_vertices = reachability_state_2D.polygon()

            # Color logic for reachable sets
            if i == 0:
                color = 'red'  
                line = '-'
            else:
                color = plt.cm.Greens(i / num_sets)  
                line = '--'

            # Create the polygon patch
            polygon_patch = Polygon(
                polygon_vertices.T, closed=True,
                facecolor=color, edgecolor='black', lw=2, alpha=0.5, linestyle=line
            )

            # Add the Polygon patch to the plot
            self.ax.add_patch(polygon_patch)

        # Set plot limits and refresh
        #self.ax.set_xlim(-5, 5)
        #self.ax.set_ylim(-3, 5)
        self.ax.set_xlim(-5, 5)
        self.ax.set_ylim(2, 8)
        self.ax.invert_yaxis()  # This makes y-axis point left
        self.ax.invert_xaxis()  # This makes y-axis point left
        self.ax.grid()

        plt.draw()
        plt.pause(0.01)  # Small pause to allow the plot to update

    def clock_callback(self, msg):
        self.last_clock_ns = (
            msg.clock.sec * 1_000_000_000
            + msg.clock.nanosec
        )

    # METHODS TO HELP CALCULATE AGE OF CALLBACKS
    def get_data_age(self, receive_time):
        if receive_time is None:
            return None

        return time.monotonic() - receive_time


    def get_message_age(self, stamp_ns):
        if stamp_ns is None or stamp_ns == 0:
            return None

        if self.last_clock_ns is None:
            return None

        return (self.last_clock_ns - stamp_ns) / 1e9


    def format_age(self, age):
        if age is None:
            return "N/A"

        return f"{age * 1000:.1f} ms"


def main(args=None):
    rclpy.init(args=args)
    node = DataLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
