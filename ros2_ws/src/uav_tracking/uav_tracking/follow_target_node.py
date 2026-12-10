import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget, State
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float64, String

from uav_tracking.vision import TargetLock, hsv_boxes, yolo_boxes

CAMERA_HFOV = 2.0
BOX_HEIGHT_M = 1.5
BOX_HALF_DEPTH_M = 0.35


def enu_quat_to_frd_roll_pitch(q):
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll_frd = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch_flu = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    pitch_frd = -pitch_flu
    return roll_frd, pitch_frd


def level_ray(px, py, width, height, roll, pitch, camera_yaw):
    focal_px = width / (2.0 * math.tan(CAMERA_HFOV / 2.0))
    image_right = (px - width / 2.0) / focal_px
    down = (py - height / 2.0) / focal_px
    forward = math.cos(camera_yaw) - image_right * math.sin(camera_yaw)
    right = math.sin(camera_yaw) + image_right * math.cos(camera_yaw)
    level_right = right * math.cos(roll) - down * math.sin(roll)
    rolled_down = right * math.sin(roll) + down * math.cos(roll)
    return (
        forward * math.cos(pitch) + rolled_down * math.sin(pitch),
        level_right,
        rolled_down * math.cos(pitch) - forward * math.sin(pitch),
    )


def geometry(box, frame_shape, roll, pitch, altitude=None, camera_yaw=0.0):
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box.bounds
    center_x = (x1 + x2) / 2.0
    forward, right, _ = level_ray(center_x, (y1 + y2) / 2.0, width, height, roll, pitch, camera_yaw)
    bearing = math.atan2(right, forward)
    if min(x1, y1, width - x2) < 3 or y2 - y1 < 12:
        return bearing, None
    top = level_ray(center_x, y1, width, height, roll, pitch, camera_yaw)
    top_slope = top[2] / math.hypot(*top[:2])
    if height - y2 < 3:
        if altitude is None or top_slope <= 0.05 or altitude <= BOX_HEIGHT_M:
            return bearing, None
        distance = (altitude - BOX_HEIGHT_M) / top_slope - BOX_HALF_DEPTH_M
        return bearing, max(0.0, distance)
    bottom = level_ray(center_x, y2, width, height, roll, pitch, camera_yaw)
    bottom_slope = bottom[2] / math.hypot(*bottom[:2])
    height_per_meter = bottom_slope - top_slope
    if height_per_meter <= 0.03:
        return bearing, None
    depth_correction = BOX_HALF_DEPTH_M * (abs(bottom_slope) + abs(top_slope))
    return bearing, (BOX_HEIGHT_M + depth_correction) / height_per_meter


def velocity(bearing, distance, desired_distance, camera_yaw=0.0):
    camera_error = math.remainder(bearing - camera_yaw, math.tau)
    yaw_limit = math.radians(25.0)
    yaw_rate = min(yaw_limit, max(-yaw_limit, camera_error * 1.5))
    if abs(camera_error) < math.radians(3.0):
        yaw_rate = 0.0
    if distance is None:
        return 0.0, 0.0, yaw_rate
    error = distance - desired_distance
    if abs(error) <= 0.35:
        return 0.0, 0.0, yaw_rate
    radial_speed = min(1.2, max(-0.9, 0.8 * error))
    return radial_speed * math.cos(bearing), radial_speed * math.sin(bearing), yaw_rate


class FollowTargetNode(Node):
    def __init__(self):
        super().__init__('follow_target_node')
        self.declare_parameter('detector_mode', 'hsv')
        self.declare_parameter('weights_path', '')
        self.declare_parameter('device', '')
        self.declare_parameter('fly', True)
        self.declare_parameter('desired_distance', 5.0)
        self.declare_parameter('min_altitude', 3.0)
        self.declare_parameter('gimbal_yaw_deg', 0.0)
        self.declare_parameter('show_window', False)

        self.detector_mode = str(self.get_parameter('detector_mode').value).lower()
        self.weights_path = str(self.get_parameter('weights_path').value)
        self.device = str(self.get_parameter('device').value)
        self.fly = bool(self.get_parameter('fly').value)
        self.desired_distance = min(10.0, max(3.0, float(self.get_parameter('desired_distance').value)))
        self.min_altitude = float(self.get_parameter('min_altitude').value)
        self.gimbal_yaw_deg = float(self.get_parameter('gimbal_yaw_deg').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        self.camera_yaw = -math.radians(self.gimbal_yaw_deg)

        self.find_boxes = hsv_boxes
        if self.detector_mode == 'yolo':
            weights = Path(self.weights_path)
            if not weights.is_file():
                raise FileNotFoundError(f'YOLO ağırlığı bulunamadı: {weights}')
            from ultralytics import YOLO
            model = YOLO(weights, task='detect')
            self.find_boxes = lambda frame: yolo_boxes(model, frame, self.device)

        self.bridge = CvBridge()
        self.lock = TargetLock()
        self.smoothed_range = None
        self.last_report = -math.inf
        self.sent_motion = False
        self.gimbal_sent = 0

        self.fcu_state = None
        self.fcu_state_at = -math.inf
        self.local_pose = None
        self.local_pose_at = -math.inf

        self.sub_image = self.create_subscription(Image, '/camera/image_raw', self._on_image, 10)
        self.sub_state = self.create_subscription(State, '/mavros/state', self._on_state, 10)
        self.sub_pose = self.create_subscription(
            PoseStamped, '/mavros/local_position/pose', self._on_pose, qos_profile_sensor_data
        )

        self.pub_setpoint = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.pub_gimbal = self.create_publisher(Float64, '/gimbal/cmd_yaw', 10)
        self.pub_status = self.create_publisher(String, '/tracking/status', 10)
        self.pub_annotated = self.create_publisher(Image, '/tracking/image_annotated', 10)

        self.gimbal_timer = self.create_timer(0.5, self._publish_initial_gimbal)
        self.get_logger().info(
            f'FollowTargetNode başlatıldı (mode={self.detector_mode}, fly={self.fly}, dist={self.desired_distance}m)'
        )

    def _publish_initial_gimbal(self):
        if self.gimbal_sent >= 4:
            self.gimbal_timer.cancel()
            return
        msg = Float64()
        msg.data = math.radians(self.gimbal_yaw_deg)
        self.pub_gimbal.publish(msg)
        self.gimbal_sent += 1

    def _on_state(self, msg: State):
        self.fcu_state = msg
        self.fcu_state_at = time.monotonic()

    def _on_pose(self, msg: PoseStamped):
        self.local_pose = msg
        self.local_pose_at = time.monotonic()

    def _guided_armed(self, now):
        return (
            self.fcu_state is not None
            and (now - self.fcu_state_at) < 2.0
            and self.fcu_state.armed
            and self.fcu_state.mode == 'GUIDED'
        )

    def _ready(self, now):
        return (
            self.fly
            and self._guided_armed(now)
            and self.local_pose is not None
            and (now - self.local_pose_at) < 0.8
            and self.local_pose.pose.position.z >= self.min_altitude
        )

    def _send_velocity(self, forward, right, yaw_rate):
        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.coordinate_frame = PositionTarget.FRAME_BODY_OFFSET_NED
        sp.type_mask = (
            PositionTarget.IGNORE_PX
            | PositionTarget.IGNORE_PY
            | PositionTarget.IGNORE_PZ
            | PositionTarget.IGNORE_AFX
            | PositionTarget.IGNORE_AFY
            | PositionTarget.IGNORE_AFZ
            | PositionTarget.IGNORE_YAW
        )
        # MAVROS baselink(FLU) -> aircraft(FRD) dönüşümü yaptığı için Y ve yaw_rate ters işaretlidir.
        sp.velocity.x = float(forward)
        sp.velocity.y = float(-right)
        sp.velocity.z = 0.0
        sp.yaw_rate = float(-yaw_rate)
        self.pub_setpoint.publish(sp)
        self.sent_motion = self.sent_motion or bool(forward or right or yaw_rate)

    def _on_image(self, msg: Image):
        frame_read = time.monotonic()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        candidates = self.find_boxes(frame)
        now = time.monotonic()

        box = self.lock.update(candidates, now)
        distance = None
        forward = right = yaw_rate = 0.0
        confirmed = box is not None and self.lock.streak >= 3 and (now - frame_read) < 0.45
        ready = self._ready(now)

        if box is not None:
            if self.local_pose is not None and (now - self.local_pose_at) < 0.8:
                roll, pitch = enu_quat_to_frd_roll_pitch(self.local_pose.pose.orientation)
                altitude = float(self.local_pose.pose.position.z) if ready else None
            else:
                roll, pitch, altitude = 0.0, 0.0, None
            bearing, distance = geometry(box, frame.shape, roll, pitch, altitude, self.camera_yaw)
            if distance is not None and self.smoothed_range is not None:
                distance = 0.40 * distance + 0.60 * self.smoothed_range
            if confirmed:
                forward, right, yaw_rate = velocity(bearing, distance, self.desired_distance, self.camera_yaw)

        self.smoothed_range = distance

        if ready:
            self._send_velocity(forward, right, yaw_rate)
        elif self.fly and self._guided_armed(now) and self.sent_motion:
            self._send_velocity(0.0, 0.0, 0.0)

        state = 'TRACKING' if (ready and confirmed) else ('WAITING' if self.fly else 'PREVIEW')
        target = ('Red box' if self.detector_mode == 'hsv' else f'ID {box.track_id}') if box else 'No target'
        range_label = f'{distance:.1f} m' if distance is not None else '-- m'
        status = f'{state} | {target} | {range_label}'
        if ready and confirmed and distance is not None:
            motion = 'HOLDING DISTANCE'
            if forward or right:
                motion = 'APPROACHING' if distance > self.desired_distance else 'BACKING AWAY'
            status += f' | {motion}'

        st_msg = String()
        st_msg.data = status
        self.pub_status.publish(st_msg)

        if now - self.last_report >= 1.0:
            self.get_logger().info(status)
            self.last_report = now

        annotated = frame.copy()
        if box is not None:
            x1, y1, x2, y2 = map(round, box.bounds)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 255, 40), 2)
        cv2.putText(annotated, status, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 255, 40), 2)

        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out_msg.header = msg.header
        self.pub_annotated.publish(out_msg)

        if self.show_window:
            cv2.imshow('Iris follow (ROS 2)', annotated)
            cv2.waitKey(1)

    def stop_drone(self):
        if self.fly and self.sent_motion and self._guided_armed(time.monotonic()):
            self._send_velocity(0.0, 0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = FollowTargetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_drone()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
