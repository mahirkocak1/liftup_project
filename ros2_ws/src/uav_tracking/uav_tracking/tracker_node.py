import math
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64, String

from uav_tracking.vision import RedBoxTracker, draw_tracking


class TrackerNode(Node):
    def __init__(self):
        super().__init__('tracker_node')
        self.declare_parameter('gimbal_yaw_deg', 0.0)
        self.declare_parameter('show_window', False)

        self.gimbal_yaw_deg = float(self.get_parameter('gimbal_yaw_deg').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        self.bridge = CvBridge()
        self.tracker = RedBoxTracker()
        self.previous_status = None
        self.gimbal_sent = 0

        self.sub_image = self.create_subscription(Image, '/camera/image_raw', self._on_image, 10)
        self.pub_annotated = self.create_publisher(Image, '/tracking/image_annotated', 10)
        self.pub_state = self.create_publisher(String, '/tracking/state', 10)
        self.pub_pixel = self.create_publisher(PointStamped, '/tracking/target_pixel', 10)
        self.pub_gimbal = self.create_publisher(Float64, '/gimbal/cmd_yaw', 10)
        self.gimbal_timer = self.create_timer(0.5, self._publish_initial_gimbal)

    def _publish_initial_gimbal(self):
        if self.gimbal_sent >= 4:
            self.gimbal_timer.cancel()
            return
        msg = Float64()
        msg.data = math.radians(self.gimbal_yaw_deg)
        self.pub_gimbal.publish(msg)
        self.gimbal_sent += 1

    def _on_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        status, center, points = self.tracker.update(frame)

        if status != self.previous_status:
            self.get_logger().info(f'Durum: {status}')
            self.previous_status = status

        state_msg = String()
        state_msg.data = status
        self.pub_state.publish(state_msg)

        if center is not None:
            pt = PointStamped()
            pt.header = msg.header
            pt.point.x = float(center[0])
            pt.point.y = float(center[1])
            self.pub_pixel.publish(pt)

        annotated = frame.copy()
        draw_tracking(annotated, status, center, points)
        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out_msg.header = msg.header
        self.pub_annotated.publish(out_msg)

        if self.show_window:
            cv2.imshow('Red box tracking (ROS 2)', annotated)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
