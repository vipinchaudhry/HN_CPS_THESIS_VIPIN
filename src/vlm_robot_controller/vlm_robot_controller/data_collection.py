
import csv
import math
import os
import time
from pathlib import Path

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

from rclpy.signals import SignalHandlerOptions


class DataCollection(Node):

    def __init__(self):
        super().__init__('data_collection')

        # Parameters
        self.declare_parameter('plan_file', '')
        self.declare_parameter('run_label', 'driving_data_turtlebot_vipin')
        self.declare_parameter('log_dir'  , '~/vlm_ws/turtlebot_vipin_reachability_data')

        self.plan_file = self.get_parameter('plan_file').value
        self.run_label = self.get_parameter('run_label').value
        self.log_dir = Path(os.path.expanduser(self.get_parameter('log_dir').value))


        # checking whether an input plan was proivded
        if not self.plan_file:
            raise ValueError(
                'Parameter plan_file is required. '
                'Example: -p plan_file:=/path/to/driving.csv'
            )

        # Read the command plan, give error if empty
        self.plan = self.read_plan(self.plan_file)
        if not self.plan:
            raise ValueError('The command plan is empty.')

        
        self.cmd_publisher     = self.create_publisher(Twist      , '/cmd_vel', 10                    )
        self.odom_subscription = self.create_subscription(Odometry, '/odom'   , self.odom_callback, 50)

        # Plan state
        self.row           = 0
        self.commanded_v   = 0.0
        self.commanded_w   = 0.0

        self.last_cmd_time = None 
        self.hold_start    = None 

        self.step          = 0     # just a counter
        self.started       = False      
        self.finished      = False    
        self.plan_finished = False  

        # Timing (timestamp of the first odom msg)
        self.start_stamp_ns = None 

        # create output folder if not there; dont raise error if already there
        self.log_dir.mkdir(parents=True, exist_ok=True) 

        # construct file output path, then open the file, create a writer, and write the rows
        self.output_file = self.log_dir / (f'{self.run_label}.csv')
        self.csv_file    = open(self.output_file, 'x', newline='') 
        self.csv_writer  = csv.writer(self.csv_file)

        self.csv_writer.writerow([
            'time',                # time since first odom in seconds
            'step',                # counter from above
            'x',                   # odom position
            'y',                   # odom position
            'yaw',                 # heading in rad
            'cmd_v',               # commanded v
            'cmd_w',               # commanded w
            'meas_v',              # measured v from odom
            'meas_w',              # measured w from odom
            'plan_row'             # plan row, starting at 1
        ])

        self.csv_file.flush() # force python to write it to file instead of just keep in memory
        
        # logging
        self.get_logger().info(f'Loaded {len(self.plan)} plan rows from {self.plan_file}')

        self.get_logger().info(f'Recording to {self.output_file}')

        self.get_logger().info('Waiting for odometry...')


    def read_plan(self, path):

        plan = [] # a list of dictionaries

        with open(path, 'r', newline='') as f:
            
            # read each csv as a dictionary, check column names, check header's existence 
            reader           = csv.DictReader(f, skipinitialspace=True)
            required_columns = {'v', 'w', 'seconds', 'change'}
            if not reader.fieldnames:
                raise ValueError('Plan CSV has no header.')

            
            # take every column name, remove whitespace from start and end and put in a list
            reader.fieldnames = [name.strip() for name in reader.fieldnames]
            
            # calculate missing columns. Must be empty, otherwise error
            missing = required_columns - set(reader.fieldnames)
            if missing:
                raise ValueError(f'Missing columns in plan CSV: {missing}')

            
            # loop through the rows (start = 2, because 1 is the header)
            for line_number, entry in enumerate(reader, start=2):
                
                if not entry or not any(value and value.strip() for value in entry.values()): # skip empty rows
                    continue


                # convert the values
                try: 
                    v = float(entry['v'])
                    w = float(entry['w'])
                    seconds = float(entry['seconds'])
                    change = entry['change'].strip().lower()

                except (ValueError, AttributeError) as e:
                    raise ValueError(
                        f'Invalid values on plan line {line_number}: {e}'
                    )

                
                # reject NaN, +-inf, reject 0 or negative durations, reject change not in {ramp, hard}
                if not all(map(math.isfinite, [v, w, seconds])):
                    raise ValueError(f'Non-finite value on plan line {line_number}')
                 
                if seconds <= 0:
                    raise ValueError(
                        f'Duration must be positive on line {line_number}'
                    )
                
                if change not in ('ramp', 'hard'):
                    raise ValueError(
                        f'Change must be ramp or hard on line {line_number}'
                    )

                
                # store the command
                plan.append({
                    'v': v,
                    'w': w,
                    'seconds': seconds,
                    'change': change
                })

        return plan # a list of dictionaries


    def next_command(self, target_v, target_w, change):
        
        # if brake, we go straight to target velocity
        if change == 'hard':    
            return target_v, target_w

        # Ramp:
        # Maximum change per command update:
        # v: 0.05 m/s
        # w: 0.20 rad/s

        delta_v = max(
            -0.05,
            min(0.05, target_v - self.commanded_v)
        )

        delta_w = max(
            -0.20,
            min(0.20, target_w - self.commanded_w)
        )

        # next velocities (since you cant go from current to target immediately)
        next_v = self.commanded_v + delta_v
        next_w = self.commanded_w + delta_w

        # Avoid floating-point leftovers
        if abs(target_v - next_v) < 1e-9:
            next_v = target_v

        if abs(target_w - next_w) < 1e-9:
            next_w = target_w

        return next_v, next_w



    def publish_command(self, v, w):
        # set v, w, other values 0, then publish
        # update internal variables and then increase counter

        msg = Twist()

        msg.linear.x  = float(v)
        msg.angular.z = float(w)

        self.cmd_publisher.publish(msg)
        
        
        self.commanded_v = float(v)
        self.commanded_w = float(w)

        self.step += 1


    # check if we reached target
    def target_reached(self, target_v, target_w):

        return (
            abs(self.commanded_v - target_v) < 1e-9
            and abs(self.commanded_w - target_w) < 1e-9
        )



    def process_plan(self, stamp_ns): # stamp_ns timestamp of last odom msg

        # First odometry message: activate first command immediately
        if not self.started:
            self.started = True
            self.last_cmd_time = stamp_ns

        else: 
            # how much time has passed since previous command update
            # if enough time passed, update the timestamp
            elapsed = (stamp_ns - self.last_cmd_time) / 1e9

            # Do not require exactly 0.1 seconds
            if elapsed < 0.09:
                return

            self.last_cmd_time = stamp_ns 

        # Check whether the current target has been held long enough
        if self.hold_start is not None:
            current_hold = (stamp_ns - self.hold_start) / 1e9

            current_duration = self.plan[self.row]['seconds']

            if current_hold >= current_duration:
                self.row += 1
                self.hold_start = None

                # If the whole plan is completed
                if self.row >= len(self.plan):
                    self.plan_finished = True
                    return

        # Get current target
        current = self.plan[self.row]

        target_v = current['v']
        target_w = current['w']
        change   = current['change']

        # Calculate and publish next command
        next_v, next_w = self.next_command(target_v, target_w, change)

        self.publish_command(next_v, next_w)

        # Start holding only once the target is reached
        if (self.hold_start is None and self.target_reached(target_v, target_w)):
            self.hold_start = stamp_ns


    def odom_callback(self, msg):

        if self.finished:
            return

        # 1. Read timestamp from the message itself
        stamp_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        # Establish time origin
        if self.start_stamp_ns is None:
            self.start_stamp_ns = stamp_ns

        elapsed_time = (
            stamp_ns - self.start_stamp_ns
        ) / 1e9

        # 2. Read position
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # Quaternion -> yaw
        q = msg.pose.pose.orientation

        sin_yaw = 2.0 * (q.w * q.z + q.x * q.y)
        cos_yaw = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)

        yaw = math.atan2(sin_yaw, cos_yaw)

        # 3. Read measured velocities
        meas_v = msg.twist.twist.linear.x
        meas_w = msg.twist.twist.angular.z

        # 4. Process plan and potentially publish next command
        self.process_plan(stamp_ns)

        # 5. Save every odometry message
        self.csv_writer.writerow([
            f'{elapsed_time:.6f}',
            self.step,
            f'{x:.6f}',
            f'{y:.6f}',
            f'{yaw:.6f}',
            f'{self.commanded_v:.6f}',
            f'{self.commanded_w:.6f}',
            f'{meas_v:.6f}',
            f'{meas_w:.6f}',
            self.row + 1
        ])

        self.csv_file.flush()

        # 6. Finish after saving the final odometry message
        if self.plan_finished:
            self.get_logger().info('Command plan completed.')
            self.finish()

    # finish safely
    def finish(self):

        if self.finished:
            return

        self.finished = True

        # Send zero command
        try:
            stop_msg = Twist()
            stop_msg.linear.x  = 0.0
            stop_msg.angular.z = 0.0
            

            if rclpy.ok():
                self.cmd_publisher.publish(stop_msg)
                time.sleep(0.2)

        except Exception as e:
            self.get_logger().error(f'Could not publish stop command: {e}')

        # Close CSV
        if hasattr(self, 'csv_file') and not self.csv_file.closed:
            self.csv_file.flush()
            self.csv_file.close()

        self.get_logger().info(f'Recording finished. Saved: {self.output_file}')


        # Shutdown ROS
        if rclpy.ok():
            rclpy.shutdown()


def main(args=None):
    # initialize ROS2, create our node
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    recorder = None

    try:
        recorder = DataCollection()
        rclpy.spin(recorder) # IMPORTANT: this keeps the node running and processes incomming messages

    except KeyboardInterrupt:
        print('\nCtrl+C received. Stopping robot...')

    except Exception as e:
        print(f'Recorder error: {e}')

    finally:
        if recorder is not None:
            recorder.finish()
            recorder.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
