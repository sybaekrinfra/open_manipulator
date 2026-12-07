"""Live difference between the Follower pose and a training start pose. Sends no commands.
Usage: /usr/bin/python3 vla/check_start.py   (stop with Ctrl+C; all joints must be within 0.10)"""
import sys, rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
START = dict(joint1=0.0629, joint2=-1.5723, joint3=1.5708, joint4=1.3330, joint5=0.0813, gripper_joint_1=0.6105)  # demo_11
class N(Node):
    def __init__(s):
        super().__init__('check_start'); s.create_subscription(JointState, '/joint_states', s.cb, 10); s.n = 0
    def cb(s, m):
        s.n += 1
        if s.n % 10: return
        p = dict(zip(m.name, m.position)); d = {k: p[k]-v for k, v in START.items() if k in p}
        bad = [k for k, x in d.items() if abs(x) > .10]
        print(' '.join(f'{k[-6:]}:{x:+.2f}' for k, x in d.items()), '| OK' if not bad and len(d) == 6 else '| move: '+','.join(bad), flush=True)
rclpy.init(); n = N()
try: rclpy.spin(n)
except KeyboardInterrupt: pass
