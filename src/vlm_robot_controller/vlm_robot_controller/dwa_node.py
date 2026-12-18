import rclpy
from rclpy.node import Node
import math
from nav_msgs.msg import Odometry  # Import Odometry message
from sensor_msgs.msg import LaserScan # Import LaserScan message
from vlm_interfaces.msg import VlmWaypoints
from std_msgs.msg import Float64MultiArray


class DwaNode(Node):
    def __init__(self):
        super().__init__('dwa_node')

        self.declare_parameter('max_v', 0.1)    # m/s      max velocity
        self.declare_parameter('max_w', 0.5)    # rad/s    max angular velocity
        self.declare_parameter('acc_v', 0.5)    # m/s^2    
        self.declare_parameter('acc_w', 2.0)    # rad/s^2 
        self.declare_parameter('w_search', 0.3) # not DWA, its fixed turning speed when VLM says search_left/right
        

        self.max_v    = self.get_parameter('max_v').get_parameter_value().double_value
        self.max_w    = self.get_parameter('max_w').get_parameter_value().double_value
        self.acc_v    = self.get_parameter('acc_v').get_parameter_value().double_value
        self.acc_w    = self.get_parameter('acc_w').get_parameter_value().double_value
        self.w_search = self.get_parameter('w_search').get_parameter_value().double_value

        self.declare_parameter('lidar_offset_x', -0.064)
        self.lidar_offset_x = self.get_parameter('lidar_offset_x').get_parameter_value().double_value

        # we take (v x w) 6 x 21 pairs of samples to try them. 126 checks is cheap in python
        # w samples odd so that straight line (w=0) always an option
        # then we simulate the robot as a circle. if any point on the path is closer than this radius to LiDAR point -> collision 
        # how long it simulates the above pairs for, too short means every path looks the same 
        # within 0.05m of waypoint we stop and wait for next VLM call
        self.declare_parameter('v_samples', 6)             
        self.declare_parameter('w_samples', 21)            
        self.declare_parameter('sim_time', 3.0)            
        self.declare_parameter('robot_radius', 0.22)       # taken from waffle_pi
        self.declare_parameter('waypoint_tolerance', 0.05) 


        self.v_samples          = self.get_parameter('v_samples').get_parameter_value().integer_value
        self.w_samples          = self.get_parameter('w_samples').get_parameter_value().integer_value
        self.sim_time           = self.get_parameter('sim_time').get_parameter_value().double_value
        self.robot_radius       = self.get_parameter('robot_radius').get_parameter_value().double_value
        self.waypoint_tolerance = self.get_parameter('waypoint_tolerance').get_parameter_value().double_value

        self.latest_vlm_msg = None
        self.latest_odom    = None 
        self.latest_scan    = None 


        self.plan_publisher = self.create_publisher(Float64MultiArray, '/parsed_plan', 10)

        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.create_subscription(VlmWaypoints, '/vlm_waypoints', self.vlm_callback, 10)


        self.create_timer(0.1, self.tick)

    # for each subscription, do a callback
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

    def scan_to_points(self, scan):
        # DWA note obstacles as points, so we take all lidar hits as points and store in the array
        # if its inf or nan we continue (i.e. skip and go to next iteration)
        points = []
        for i, range_beam_i in enumerate(scan.ranges):
            if math.isinf(range_beam_i) or math.isnan(range_beam_i) or (range_beam_i < scan.range_min) or (range_beam_i > scan.range_max):
                continue

            angle_beam_i = scan.angle_min + i * scan.angle_increment
            x_beam_i = range_beam_i * math.cos(angle_beam_i) + self.lidar_offset_x
            y_beam_i = range_beam_i * math.sin(angle_beam_i)

            points.append((x_beam_i, y_beam_i)) # do as tuple so we can easily tell the points
            
        return points

    def tick(self):
        # if empty we return
        if (self.latest_odom is None) or (self.latest_vlm_msg is None) or (self.latest_scan is None):
            self.publish_plan(0.0, 0.0)
            return

        points = self.scan_to_points(self.latest_scan)
        if points:
            closest = min(points, key=lambda p: math.hypot(p[0], p[1]))
            self.get_logger().info(str([(round(x, 2), round(y, 2)) for x, y in points]),throttle_duration_sec=1.0)                
        
        
        
        vlm_status = self.latest_vlm_msg.status
        
        if (vlm_status == "search_left"):
            self.publish_plan(0.0, self.w_search)
        
        elif (vlm_status == "search_right"):
            self.publish_plan(0.0, -self.w_search)
        
        elif (vlm_status== "go"):
            # if waypoints are empty
            if (not self.latest_vlm_msg.waypoints):
                self.publish_plan(0.0, 0.0)
                return

            waypoint   = self.latest_vlm_msg.waypoints[0]
            waypoint_x = waypoint.x
            waypoint_y = waypoint.y

            # now see if distance is <= waypoint tolerance. if it is, stop. otherwise actions
            distance_to_waypoint = math.hypot(waypoint_x - self.odom_x, waypoint_y - self.odom_y)
            if distance_to_waypoint <= self.waypoint_tolerance:
                self.publish_plan(0.0, 0.0)
                return
            else:
                self.publish_plan(0.0, 0.0) # TODO dwa implementation
                return
        
        else: # arrived or not_found, we just sit still
            self.publish_plan(0.0, 0.0)
            return

        return


def main(args=None):

    rclpy.init(args=args)
    node = DwaNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()