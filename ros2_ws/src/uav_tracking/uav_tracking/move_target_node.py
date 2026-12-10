import math
import time

import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

DEFAULT_PERIOD = {'line': 12.0, 'slalom': 40.0, 'range': 28.0}


def target_position(phase, end_y, pattern):
    angle = math.tau * phase
    if pattern == 'range':
        return 0.0, 8.0 + 2.5 * math.sin(angle)
    x = end_y * (1.0 - math.cos(angle)) / 2.0
    if pattern == 'slalom':
        return x + 0.35 * abs(end_y) * math.sin(2.0 * angle), 8.0 + 2.5 * math.sin(angle)
    return x, 8.0


class MoveTargetNode(Node):
    def __init__(self):
        super().__init__('move_target_node')
        self.declare_parameter('pattern', 'line')
        self.declare_parameter('end_y', -3.0)
        self.declare_parameter('period', 12.0)
        self.declare_parameter('update_hz', 20.0)

        self.pattern = str(self.get_parameter('pattern').value)
        if self.pattern not in DEFAULT_PERIOD:
            raise ValueError(f'Geçersiz pattern: {self.pattern}')
        self.end_y = float(self.get_parameter('end_y').value)
        self.period = float(self.get_parameter('period').value)
        update_hz = float(self.get_parameter('update_hz').value)

        self.cli = self.create_client(SetEntityPose, '/world/tracking_world/set_pose')
        self.start = time.monotonic()
        self.timer = self.create_timer(1.0 / update_hz, self._on_timer)
        self.get_logger().info(f'Hedef kutu hareketi başlatıldı (pattern={self.pattern}, period={self.period}s)')

    def _on_timer(self):
        if not self.cli.service_is_ready():
            return
        phase = ((time.monotonic() - self.start) % self.period) / self.period
        x, y = target_position(phase, self.end_y, self.pattern)
        req = SetEntityPose.Request()
        req.entity.name = 'target'
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = 0.75
        req.pose.orientation.w = 1.0
        self.cli.call_async(req)


def main(args=None):
    rclpy.init(args=args)
    node = MoveTargetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
