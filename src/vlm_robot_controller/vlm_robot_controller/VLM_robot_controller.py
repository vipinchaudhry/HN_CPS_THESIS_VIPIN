#!/usr/bin/env python3


import rclpy
import time
from rclpy.node import Node
from nav_msgs.msg import Odometry  # Import Odometry message
from geometry_msgs.msg import Twist
from custom_msgs.srv import ChatPrompt
import openai
import os # added by vipin for testing (also im using gemini 2.5 flash)
import re  # Import regular expression module for better parsing
from sensor_msgs.msg import LaserScan
import math
from collections import deque
import numpy as np  # For handling U_full, X_0T, and X_1T arrays
from std_msgs.msg import Float64MultiArray

from pyzonotope.Zonotope import Zonotope
from pyzonotope.SafetyLayer import SafetyLayer
import random 

# new imports for image subscription
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2, base64

import anthropic  # Import the Anthropic library for Claude API


class VLMRobotControllerNode(Node):
    def __init__(self):
        super().__init__("vlm_safe_robot_controller")
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_timer(0.1, self.trigger_odom_callback)
        self.publisher = self.create_publisher(Float64MultiArray, "/parsed_plan", 10)

        # Store latest odometry message
        self.latest_odom = None
        # Set your OpenAI API key
        # commented by vipin self.api_key = 'sk-<your-api-key>'  # Replace with secure method (e.g., environment variable)
        # commented by vipin openai.api_key = self.api_key
        # added by vipin quota guard, free tier allows 15 requests/min, so at least 4.5 s between LLM calls.
        self.last_llm_call_time = 0.0
        self.min_gap = 4.5

        #added by vipin cuz im testing with gemini 2.5 flash. 
        #self.api_key = os.environ['GOOGLE_API_KEY']
        #openai.api_key = self.api_key
        #openai.api_base = "https://generativelanguage.googleapis.com/v1beta/openai"

        """this was is to use the Claude API with openAI path"""
        #self.api_key = os.environ['ANTHROPIC_API_KEY']
        #openai.api_key = self.api_key
        #openai.api_base = "https://api.anthropic.com/v1"

        """this is to use the Claude API with Anthropic path"""
        self.client = anthropic.Anthropic()            # reads ANTHROPIC_API_KEY from the environment

        self.model_name = "claude-haiku-5-5"
        self.call_counter = 0
        self.call_counter_max = 100
        self.max_tokens = 100
        self.max_reached = False

        # Create a ROS 2 service 
        self.srv = self.create_service(ChatPrompt, 'vlm_gemini_ask', self.service_callback)

        # Variables to store the latest data
        self.linear_x = 0.0
        self.angular_z = 0.0
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.yaw = 0.0
        self.previous_linear_x = 0.0
        self.previous_angular_z = 0.0

        # in __init__: look at how the existing /scan subscription is written: same pattern
        self.bridge = CvBridge()
        self.latest_image = None
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)   # 10 = queue size

        # variable to stop doing api calls, and to output correctly in terminal
        self.goal_reached = False
        
       # Subscription to LaserScan topic
        self.scan_subscription = self.create_subscription(
            LaserScan,
            '/scan',  # Change this topic if necessary
            self.laser_scan_callback,
            20
        )

        # Subscription to cmd_vel topic
        self.cmd_vel_subscription = self.create_subscription(
            Twist,
            '/cmd_vel',  # Change this topic if necessary
            self.cmd_vel_callback,
            10
        )

        # Subscription to odom topic
        self.odom_subscription = self.create_subscription(
            Odometry,
            '/odom',  # Change this topic if necessary
            self.odom_callback2,
            10
        )


        # Buffers for cmd_vel and odom data
        self.cmd_vel_buffer = deque(maxlen=10)
        self.odom_buffer = deque(maxlen=10)
        self.Lidar_readings = np.zeros(19)  # Allocate for 360 degrees of LiDAR data

        # Initialize state arrays
        self.U_full = np.zeros((2, 100))  # 2×100 for linear and angular velocities
        self.X_0T = np.zeros((3, 100))  # 3×100 for x, y, and yaw
        self.X_1T = np.zeros((3, 100))  # 3×100 for velocities


    def publish_parsed_plan(self, parsed_plan):
       msg = Float64MultiArray()
       msg.data = parsed_plan.flatten().tolist()  # Convert to 1D list
       self.publisher.publish(msg)
        
    def image_callback(self, msg):
        # only store the latest image, no need to process it here. The processing will be done in odom_callback when needed.
        # store the raw image, no conversion, no b64, no try, no cv2
        self.latest_image = msg


    def trigger_odom_callback(self):
        if self.latest_odom:
            self.odom_callback(self.latest_odom)

    def odom_callback(self, odo: Odometry):
        if self.goal_reached:
            # self.get_logger().info("Goal reached. No further processing.")
            # here dont do cuz this runs dozens of times per second. here just return.
            return #"Goal reached. No further processing."

        if self.max_reached:
            #self.get_logger().info(f"Counter exceeded {self.call_counter_max}. No further processing.")
            return #"Counter exceeded. No further processing."

        # do this check before the LLM call
        if self.call_counter >= self.call_counter_max:
            self.publish_parsed_plan(np.zeros((3, 2)))  # Publish zero velocities to stop the robot
            self.get_logger().info(f"Counter exceeded {self.call_counter_max}. No further processing.")
            self.max_reached = True
            return #"Counter exceeded. No further processing."

        now = time.monotonic()
        if now - self.last_llm_call_time < self.min_gap:
            return
            
        self.last_llm_call_time = now

        
        # if self.latest_image is None, nothing has arrived yet, so we can skip the processing. This is a safety check.
        if self.latest_image is None:
            self.get_logger().info("No image received yet. Skipping this odom callback.")
            return
        # otherwise, log latest_image_width and height
        # the _ should be returned with a log if it is false
        self.get_logger().info(f"Latest image received: width={self.latest_image.width}, height={self.latest_image.height}")
        try:
            cv_image = self.bridge.imgmsg_to_cv2(self.latest_image, desired_encoding='bgr8')
            success, buffer = cv2.imencode('.jpg', cv_image)
            if not success:
                self.get_logger().error("Error encoding image.")
                return
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')

        except Exception as e:
            self.get_logger().error(f"Error converting image: {e}")
            return



        # Get the current position from Odometry message
        current_x = odo.pose.pose.position.x
        current_y = odo.pose.pose.position.y
        current_theta = self.yaw

        # Home  (default)
        #x_goal = -3
        #y_goal = 4

        # World (default)
        #x_goal = -2.0
        #y_goal = -5.5

    
        # vlm world goal
        #---------------------------------------------------------------------------------------------------------------------#
        # if we use the default (-2, -0.5), the robot detects the wall within its 1m obstacle thingy and just starts spinning. 
        # t1: ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py x_pose:=-2.0 y_pose:=-1.5
        # if not spawned then with gazebo open in t4: ros2 run gazebo_ros spawn_entity.py -entity waffle_pi -file /opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf -x -2.0 -y -1.5 -z 0.01
        # start pos is (-2, -1.5)
        #---------------------------------------------------------------------------------------------------------------------#

        x_goal = -2.0
        y_goal = -4.0

        # vlm room goal (for this run, start pos it default (-2, -0.5))
        #--------------------------------------------------------------#
        #x_goal = -3.0
        #y_goal = 4.0


        reaching_radius = np.sqrt((current_x - x_goal)**2 + (current_y - y_goal)**2)
        LOS =   math.atan2(y_goal - current_y, x_goal - current_x)
        print(reaching_radius)
        
        # This prompt is sent to ChatGPT to move the robot to the goal position.
        prompt = (
            f"You are the motion controller of a 2D differential drive robot (TurtleBot3). "
            f"Generate control inputs (linear and angular velocities) to move the robot to the target position (x={x_goal}, y={y_goal}) "
            "while avoiding obstacles detected by a Lidar sensor. "
            "The robot's state is (x, y, theta) with reaching radius R. The LOS angle to the target is given as LOS. "
            f"Current state: x={current_x}, y={current_y}, theta={current_theta}, R={reaching_radius}, LOS={LOS}. "
            "The robot is controlled by: "
            "- Linear velocity (LVel) in [0.05, 0.1] m/s. "
            "- Angular velocity (AVel) in [-0.1, 0.1] rad/s which positive value turn CCW. "
            "Each of the three steps lasts 0.1 s, but only the first step is executed and keeps running until the next answer arrives, ~ 2-5 seconds later (sometimes much longer). Choose commands that are safe to hold for many seconds, and stop turning once you face the goal. "
            "Lidar has 18 beams (-45° to +45°), values in meters (3.5 means no obstacle). The first value is the robot's right (-45°) and the last value is its left (+45°). The beams are approximately 5.3° apart. "
            f"Current Lidar readings: {self.Lidar_readings}. "
            "Move the robot to the target position by minimizing R while maintaining the yaw angle along the line of sight (LOS). "
            "Rmemeber the colation of obstacles an do not move the robot to the obstales which you already have seen. "
            "Output exactly in this format: LVel:[v1,v2,v3] AVel:[w1,w2,w3] "
            "where v1-v3 are linear velocities and w1-w3 are angular velocities. "
            "Do NOT include any extra words, only return the required format. "
            f"An image of the robot's current view is provided. "
        )


        

        # Get ChatGPT response
        chat_response = self.get_chat_gpt_response(prompt, image_b64=jpg_as_text)
        parsed_plan = self.parse_chat_response(chat_response)

        # Perform safety check and publish commands
        if reaching_radius < 0.5:
            parsed_plan[0, 0] = 0.0
            parsed_plan[0, 1] = 0.0
        
        self.publish_parsed_plan(parsed_plan)
        #print(parsed_plan)

        if reaching_radius < 0.5: 
            self.goal_reached = True
            self.get_logger().info("Goal reached. No further processing.")



    
    def service_callback(self, request, response):
        response.response = self.get_chat_gpt_response(request.prompt)
        return response


    # two differnt types of message structures, one with image and one without image. 
    # we dont do the create thing twice, we just do it one and use the appropriate message structure


    
    def get_chat_gpt_response(self, prompt, image_b64=None):

        self.call_counter += 1

        # Construct the message
        content = [{"type": "text", "text": prompt}]

        if image_b64 is not None: # if there is image we append it to the message
            #content.append({
            #    "type": "image_url",
            #    "image_url": {
            #        "url": f"data:image/jpeg;base64,{image_b64}"
            #    }
            #})
            content.append({
                "type": "image",
                "source": {"type": "base64",
                               "media_type": "image/jpeg",
                               "data": image_b64}                # just the base64 string, no "data:image/jpeg;base64," prefix
            })

        messages = [{"role": "user", "content": content}]


        timing_start = time.monotonic()

        try:
            """ openai path syntax """
            #response = openai.ChatCompletion.create(
            #                model=self.model_name,
            #                messages=messages,
            #                temperature=0.1,
            #                max_tokens=self.max_tokens
            #            )


            # anthropic path syntax (NO TEMPERATURE PARAMETER, NO MESSAGES PARAMETER, NO ROLE PARAMETER)
            response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            thinking={"type": "disabled"},
            messages=[{"role": "user", "content": content}]
            )

            timing_end = time.monotonic()

            # these two belong to openai path syntax
            #prompt_tokens = response.usage.prompt_tokens
            #response_text = response.choices[0].message.content
            #output_tokens = response.usage.completion_tokens

            # belongs to anthropic path syntax
            response_text = response.content[0].text
            input_tokens  = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            # openai path syntax
            #print(f'{self.model_name} prompt tokens used: {prompt_tokens}')
            #print(f'{self.model_name} response: {response_text}')
            #print(f'Time taken for {self.model_name} response: {timing_end - timing_start:.2f} seconds')
            #print(f'{self.model_name} output tokens used: {output_tokens}')

            # anthropic path syntax
            print(f'{self.model_name} input tokens used: {input_tokens}')
            print(f'{self.model_name} response: {response_text}')
            print(f'Time taken for {self.model_name} response: {timing_end - timing_start:.2f} seconds')
            print(f'{self.model_name} output tokens used: {output_tokens}')

            return response_text

        except Exception as e:
            timing_end = time.monotonic()

            #self.get_logger().error(f'Error calling OpenAI API: {e}')
            #print(f'Time taken for Gemini 3.5 Flash Lite response: {timing_end - timing_start:.2f} seconds')

            
            self.get_logger().error(f'Error calling {self.model_name} API: {e}')
            print(f'Time taken for {self.model_name} response: {timing_end - timing_start:.2f} seconds')
            return "Error retrieving response from Haiku."



    def parse_chat_response(self, response):
        """
        Parse the ChatGPT response to extract linear and angular velocities as 2D arrays.
        The response is assumed to be a string like: "LVel:[0.1, 0.1, 0.1] AVel:[0.0, 0.0, 0.0]".
        """
        try:
            # Log the raw response for debugging
            self.get_logger().info(f"Raw response: {response}")

            # Use regex to match both LVel and AVel arrays
            match_lvel = re.search(r'LVel:\s*\[([^\]]+)\]', response)
            match_avel = re.search(r'AVel:\s*\[([^\]]+)\]', response)

            if match_lvel and match_avel:
                # Log the matched portions (optional for debugging)
                ##self.get_logger().info(f"Matched AVel: {match_avel.group(1)}")

                # Extract the matched strings containing numbers for both LVel and AVel
                lvel_str = match_lvel.group(1)
                avel_str = match_avel.group(1)

                # Convert the strings to lists of floats
                lvel_values = [float(x.strip()) for x in lvel_str.split(',')]
                avel_values = [float(x.strip()) for x in avel_str.split(',')]

                # Ensure both arrays have the same length (3 elements each)
                if len(lvel_values) == 3 and len(avel_values) == 3:
                    # Combine both lists into a 2D array: [[LVel_x, LVel_y, LVel_z], [AVel_x, AVel_y, AVel_z]]
                    velocities = np.array([lvel_values, avel_values]).T
                    return velocities
                else:
                    raise ValueError("Both LVel and AVel should contain exactly 3 elements.")
            else:
                raise ValueError("Invalid response format: Could not find 'LVel' or 'AVel' arrays.")

        except Exception as e:
            # Log the error (optional for debugging)
            self.get_logger().error(f"Error parsing response: {e}")

            # Return a safe default velocities array (2x3 zero array) if parsing fails
            return np.zeros((3, 2))

    
    def laser_scan_callback(self, msg):
        # Filter and store valid LiDAR range values
        self.Lidar_readings = np.array(msg.ranges)

        for i in range(len(self.Lidar_readings)):
                if self.Lidar_readings[i] == float('Inf'):
                    self.Lidar_readings[i] = 3.5  # Replace infinite readings with 3.5
                elif np.isnan(self.Lidar_readings[i]):
                    self.Lidar_readings[i] = 0.0001  # Replace NaN values with 0

        #self.get_logger().info(f"Filtered LiDAR readings: {self.Lidar_readings}")



    def cmd_vel_callback(self, msg):
        self.linear_x = msg.linear.x
        self.angular_z = msg.angular.z

    def odom_callback2(self, msg):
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


def main(args=None):
    rclpy.init(args=args)
    node = VLMRobotControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
