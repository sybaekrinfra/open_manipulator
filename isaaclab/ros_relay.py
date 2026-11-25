"""Forward ROS leader commands to the simulator without loading ROS into Kit."""

import argparse
import json
import socket
import time

from commands import DEFAULT_PORT, JOINT_NAMES, ordered_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default="/leader/joint_trajectory")
    parser.add_argument("--message_type", choices=("trajectory", "joint_state"), default="trajectory")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory

    class Relay(Node):
        def __init__(self):
            super().__init__("omx_isaaclab_command_relay")
            self.transport = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.last_warning = 0.0
            self.subscription = self.create_subscription(
                JointTrajectory if args.message_type == "trajectory" else JointState,
                args.topic, self.receive, qos_profile_sensor_data,
            )
            self.get_logger().info(f"{args.topic} -> localhost:{args.port}; positions [rad]")

        def receive(self, msg):
            try:
                if args.message_type == "trajectory":
                    if len(msg.points) != 1:
                        raise ValueError("Only a single immediate trajectory point is supported")
                    point = msg.points[0]
                    if point.time_from_start.sec or point.time_from_start.nanosec:
                        raise ValueError("Timed trajectories need a trajectory controller")
                    positions = ordered_positions(msg.joint_names, point.positions)
                else:
                    positions = ordered_positions(msg.name, msg.position)
            except (ValueError, KeyError, TypeError) as error:
                if time.monotonic() - self.last_warning > 2.0:
                    self.get_logger().warning(f"Rejected command: {error}")
                    self.last_warning = time.monotonic()
                return
            packet = json.dumps({
                "names": JOINT_NAMES, "positions": positions, "monotonic": time.monotonic(),
            }).encode()
            self.transport.sendto(packet, ("127.0.0.1", args.port))

    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.transport.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
