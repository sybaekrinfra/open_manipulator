import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory


class TrajectoryToIsaac(Node):
    def __init__(self):
        super().__init__("trajectory_to_isaac")

        self.publisher = self.create_publisher(
            JointState, "/isaac/joint_command", 1
        )
        self.subscription = self.create_subscription(
            JointTrajectory,
            "/leader/joint_trajectory",
            self.on_trajectory,
            qos_profile_sensor_data,
        )

    def on_trajectory(self, msg):
        # 현재 OMX Teleoperation의 단일 즉시 목표점만 처리합니다.
        if len(msg.points) != 1:
            return

        point = msg.points[0]
        if point.time_from_start.sec or point.time_from_start.nanosec:
            return

        if not msg.joint_names:
            return
        if len(msg.joint_names) != len(point.positions):
            return
        if not all(math.isfinite(value) for value in point.positions):
            return

        command = JointState()
        command.header.stamp = self.get_clock().now().to_msg()
        command.name = list(msg.joint_names)
        command.position = list(point.positions)
        self.publisher.publish(command)


def main():
    rclpy.init()
    node = TrajectoryToIsaac()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
    
