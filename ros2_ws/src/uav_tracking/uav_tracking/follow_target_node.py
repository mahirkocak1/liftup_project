import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget, RCIn, State
from mavros_msgs.srv import SetMode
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
        self.declare_parameter('desired_distance', 1.5)
        self.declare_parameter('min_altitude', 0.3)
        self.declare_parameter('gimbal_yaw_deg', 0.0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('search_when_lost', True)
        self.declare_parameter('search_yaw_rate_deg', 25.0)
        self.declare_parameter('search_lost_grace_sec', 1.5)
        self.declare_parameter('land_rc_channel', 7)
        self.declare_parameter('land_rc_pwm_threshold', 1700)
        self.declare_parameter('land_approach_altitude', 3.8)
        self.declare_parameter('land_gimbal_pitch_deg', 88.0)
        self.declare_parameter('land_max_horiz_speed', 0.35)
        self.declare_parameter('land_kp', 0.85)
        self.declare_parameter('land_descent_speed', 0.28)
        self.declare_parameter('touchdown_vz_threshold', 0.08)

        self.detector_mode = str(self.get_parameter('detector_mode').value).lower()
        self.weights_path = str(self.get_parameter('weights_path').value)
        self.device = str(self.get_parameter('device').value)
        self.fly = bool(self.get_parameter('fly').value)
        self.desired_distance = min(10.0, max(0.8, float(self.get_parameter('desired_distance').value)))
        self.min_altitude = float(self.get_parameter('min_altitude').value)
        self.gimbal_yaw_deg = float(self.get_parameter('gimbal_yaw_deg').value)
        self.show_window = bool(self.get_parameter('show_window').value)
        self.camera_yaw = math.radians(self.gimbal_yaw_deg)

        self.search_when_lost = bool(self.get_parameter('search_when_lost').value)
        self.search_yaw_rate = math.radians(float(self.get_parameter('search_yaw_rate_deg').value))
        self.search_lost_grace_sec = float(self.get_parameter('search_lost_grace_sec').value)

        self.land_rc_channel = int(self.get_parameter('land_rc_channel').value)
        self.land_rc_pwm_threshold = int(self.get_parameter('land_rc_pwm_threshold').value)
        self.land_approach_altitude = float(self.get_parameter('land_approach_altitude').value)
        self.land_gimbal_pitch_deg = float(self.get_parameter('land_gimbal_pitch_deg').value)
        self.land_max_horiz_speed = float(self.get_parameter('land_max_horiz_speed').value)
        self.land_kp = float(self.get_parameter('land_kp').value)
        self.land_descent_speed = float(self.get_parameter('land_descent_speed').value)
        self.touchdown_vz_threshold = float(self.get_parameter('touchdown_vz_threshold').value)

        self.find_boxes = hsv_boxes
        if self.detector_mode == 'yolo':
            weights = Path(self.weights_path)
            if not weights.is_file():
                raise FileNotFoundError(f'YOLO weights not found: {weights}')
            from ultralytics import YOLO
            model = YOLO(weights, task='detect')
            self.find_boxes = lambda frame: yolo_boxes(model, frame, self.device)

        self.bridge = CvBridge()
        self.lock = TargetLock()
        self.smoothed_range = None
        self.last_valid_distance = None
        self.last_valid_bearing = 0.0
        self.last_seen_at = -math.inf
        self.last_report = -math.inf
        self.sent_motion = False
        self.gimbal_sent = 0

        self.fcu_state = None
        self.fcu_state_at = -math.inf
        self.local_pose = None
        self.local_pose_at = -math.inf
        self.actual_vz = 0.0

        self.land_on_target = False
        self.landing_stage = ''
        self.land_start_at = 0.0
        self.land_initial_bearing = 0.0
        self.land_initial_dist = 1.5
        self.vel_est_sample = None
        self.target_vel_fwd = 0.0
        self.target_vel_right = 0.0
        self.last_cmd_fwd = 0.0
        self.last_cmd_right = 0.0
        self.still_since = None
        self.final_land_sent = False
        self.rc_land_switch_high = False

        self.sub_image = self.create_subscription(Image, '/camera/image_raw', self._on_image, 10)
        self.sub_state = self.create_subscription(State, '/mavros/state', self._on_state, 10)
        self.sub_pose = self.create_subscription(
            PoseStamped, '/mavros/local_position/pose', self._on_pose, qos_profile_sensor_data
        )
        self.sub_rc = self.create_subscription(RCIn, '/mavros/rc/in', self._on_rc_in, 10)

        self.pub_setpoint = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.pub_gimbal = self.create_publisher(Float64, '/gimbal/cmd_yaw', 10)
        self.pub_gimbal_pitch = self.create_publisher(Float64, '/gimbal/cmd_pitch', 10)
        self.pub_status = self.create_publisher(String, '/tracking/status', 10)
        self.pub_annotated = self.create_publisher(Image, '/tracking/image_annotated', 10)
        self.cli_set_mode = self.create_client(SetMode, '/mavros/set_mode')

        self.gimbal_timer = self.create_timer(0.5, self._publish_initial_gimbal)
        self.get_logger().info(
            f'FollowTargetNode initiated (mode={self.detector_mode}, fly={self.fly}, '
            f'dist={self.desired_distance}m, min_alt={self.min_altitude}m, '
            f'show_window={self.show_window}, search={self.search_when_lost}, land_rc=CH{self.land_rc_channel})'
        )

    def _set_gimbal_pitch_deg(self, pitch_deg: float):
        msg = Float64()
        msg.data = math.radians(pitch_deg)
        self.pub_gimbal_pitch.publish(msg)

    def _publish_initial_gimbal(self):
        if self.gimbal_sent >= 4:
            self.gimbal_timer.cancel()
            return
        msg = Float64()
        msg.data = math.radians(self.gimbal_yaw_deg)
        self.pub_gimbal.publish(msg)
        self._set_gimbal_pitch_deg(0.0)
        self.gimbal_sent += 1

    def _reset_landing_state(self):
        self.land_on_target = False
        self.landing_stage = ''
        self.vel_est_sample = None
        self.target_vel_fwd = 0.0
        self.target_vel_right = 0.0
        self.still_since = None
        self.final_land_sent = False
        self._set_gimbal_pitch_deg(0.0)

    def _start_landing_state(self, trigger_source: str):
        self.land_on_target = True
        self.landing_stage = 'CLIMB_AND_AIM'
        self.land_start_at = time.monotonic()
        self.land_initial_bearing = self.last_valid_bearing
        self.land_initial_dist = self.last_valid_distance if self.last_valid_distance is not None else 1.5
        self.vel_est_sample = None
        self.target_vel_fwd = 0.0
        self.target_vel_right = 0.0
        self.still_since = None
        self.final_land_sent = False
        self._set_gimbal_pitch_deg(self.land_gimbal_pitch_deg)
        self.get_logger().info(
            f'[{trigger_source}] LAND_ON_TARGET engaged -> Climbing to {self.land_approach_altitude}m '
            f'& pitching gimbal to {self.land_gimbal_pitch_deg} deg.'
        )

    def _set_fcu_mode(self, mode_name: str):
        if not self.cli_set_mode.service_is_ready():
            self.get_logger().warn(f'/mavros/set_mode not ready; cannot switch to {mode_name}')
            return False
        req = SetMode.Request()
        req.custom_mode = mode_name
        self.cli_set_mode.call_async(req)
        return True

    def _on_rc_in(self, msg: RCIn):
        idx = self.land_rc_channel - 1
        if idx < 0 or idx >= len(msg.channels):
            return
        pwm = msg.channels[idx]
        if pwm <= 0:
            return

        is_high = pwm >= self.land_rc_pwm_threshold
        is_low = 900 < pwm < 1300
        armed = self.fcu_state is not None and self.fcu_state.armed

        if is_high and not self.rc_land_switch_high:
            self.rc_land_switch_high = True
            if armed and not self.land_on_target and not self.final_land_sent:
                self._start_landing_state(f'RC{self.land_rc_channel}={pwm}')
        elif is_low:
            self.rc_land_switch_high = False
            if self.land_on_target and not self.final_land_sent:
                self._reset_landing_state()
                self.get_logger().info(
                    f'[RC{self.land_rc_channel}={pwm}] LAND_ON_TARGET aborted; gimbal leveled & resuming tracking.'
                )

    def _on_state(self, msg: State):
        self.fcu_state = msg
        self.fcu_state_at = time.monotonic()
        if not msg.armed:
            if self.land_on_target or self.final_land_sent:
                self._reset_landing_state()
        elif msg.mode == 'BRAKE' and not self.land_on_target and not self.final_land_sent:
            self._start_landing_state('FCU MODE BRAKE')
            self._set_fcu_mode('GUIDED')

    def _on_pose(self, msg: PoseStamped):
        now = time.monotonic()
        if self.local_pose is not None and self.local_pose_at > 0.0:
            dt = now - self.local_pose_at
            if dt > 0.01:
                raw_vz = (msg.pose.position.z - self.local_pose.pose.position.z) / dt
                self.actual_vz = 0.4 * raw_vz + 0.6 * self.actual_vz
        self.local_pose = msg
        self.local_pose_at = now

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
            and (self.land_on_target or self.local_pose.pose.position.z >= self.min_altitude)
        )

    def _send_velocity(self, forward, right, yaw_rate, down=0.0):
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

        sp.velocity.x = float(forward)
        sp.velocity.y = float(-right)
        sp.velocity.z = float(-down)
        sp.yaw_rate = float(-yaw_rate)
        self.pub_setpoint.publish(sp)
        self.last_cmd_fwd = float(forward)
        self.last_cmd_right = float(right)
        self.sent_motion = self.sent_motion or bool(forward or right or yaw_rate or down)

    def _on_image(self, msg: Image):
        frame_read = time.monotonic()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        frame_h, frame_w = frame.shape[:2]
        candidates = self.find_boxes(frame)
        now = time.monotonic()

        box = self.lock.update(candidates, now)
        distance = None
        bearing = None
        forward = right = yaw_rate = down = 0.0
        confirmed = box is not None and self.lock.streak >= 3 and (now - frame_read) < 0.45
        ready = self._ready(now)
        searching = False

        if self.local_pose is not None and (now - self.local_pose_at) < 0.8:
            roll, pitch = enu_quat_to_frd_roll_pitch(self.local_pose.pose.orientation)
            altitude = float(self.local_pose.pose.position.z)
        else:
            roll, pitch, altitude = 0.0, 0.0, None

        if not self.land_on_target:
            if box is not None:
                self.last_seen_at = now
                alt_for_geom = altitude if ready else None
                bearing, distance = geometry(box, frame.shape, roll, pitch, alt_for_geom, self.camera_yaw)
                if distance is not None and self.smoothed_range is not None:
                    distance = 0.40 * distance + 0.60 * self.smoothed_range
                if bearing is not None:
                    self.last_valid_bearing = bearing
                if distance is not None:
                    self.last_valid_distance = distance
                if confirmed:
                    forward, right, yaw_rate = velocity(bearing, distance, self.desired_distance, self.camera_yaw)
            elif ready and self.search_when_lost:
                if (now - self.last_seen_at) >= self.search_lost_grace_sec:
                    yaw_rate = self.search_yaw_rate
                    searching = True
        else:
            self._set_gimbal_pitch_deg(self.land_gimbal_pitch_deg)
            if box is not None:
                self.last_seen_at = now

            if ready and not self.final_land_sent:
                if self.landing_stage == 'CLIMB_AND_AIM':
                    elapsed = now - self.land_start_at
                    cur_alt = altitude if altitude is not None else 3.0
                    down = -0.45 if cur_alt < (self.land_approach_altitude - 0.10) else 0.0

                    # Advance slowly only until the box enters the middle of the downward view
                    box_centered_enough = box is not None and box.bounds[3] >= (frame_h * 0.45)
                    if elapsed < 1.8 and not box_centered_enough:
                        advance_speed = 0.35
                        forward = advance_speed * math.cos(self.land_initial_bearing)
                        right = advance_speed * math.sin(self.land_initial_bearing)

                    if elapsed >= 0.9 and (cur_alt >= self.land_approach_altitude - 0.15 or elapsed >= 2.4):
                        self.landing_stage = 'ALIGN_AND_DESCEND'
                        self.vel_est_sample = None
                        self.still_since = None
                        self.get_logger().info('Gimbal down & altitude ready -> Stage: ALIGN_AND_DESCEND.')

                elif self.landing_stage == 'ALIGN_AND_DESCEND':
                    cur_alt = altitude if altitude is not None else 3.0
                    h_above_box = max(0.25, cur_alt - BOX_HEIGHT_M)

                    if box is not None:
                        x1, y1, x2, y2 = box.bounds
                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0
                        focal_px = frame_w / (2.0 * math.tan(CAMERA_HFOV / 2.0))

                        dx_m = ((frame_h / 2.0 - cy) / focal_px) * h_above_box
                        dy_m = ((cx - frame_w / 2.0) / focal_px) * h_above_box

                        # Compensate for drone roll/pitch so body tilt does not cause false jumps
                        dx_m += h_above_box * math.tan(max(-0.25, min(0.25, pitch)))
                        dy_m -= h_above_box * math.tan(max(-0.25, min(0.25, roll)))

                        # Low-noise moving target velocity estimation (updated every ~0.12s when calm)
                        if abs(roll) < 0.08 and abs(pitch) < 0.08:
                            if self.vel_est_sample is None:
                                self.vel_est_sample = (now, dx_m, dy_m)
                            else:
                                dt_vel = now - self.vel_est_sample[0]
                                if dt_vel >= 0.12:
                                    obs_vx = (dx_m - self.vel_est_sample[1]) / dt_vel + self.last_cmd_fwd
                                    obs_vy = (dy_m - self.vel_est_sample[2]) / dt_vel + self.last_cmd_right
                                    obs_vx = min(0.50, max(-0.50, obs_vx))
                                    obs_vy = min(0.50, max(-0.50, obs_vy))
                                    self.target_vel_fwd = 0.12 * obs_vx + 0.88 * self.target_vel_fwd
                                    self.target_vel_right = 0.12 * obs_vy + 0.88 * self.target_vel_right
                                    self.vel_est_sample = (now, dx_m, dy_m)
                        else:
                            self.vel_est_sample = None

                        horiz_err = math.hypot(dx_m, dy_m)
                        distance = horiz_err

                        # Damped horizontal speed limit (slower near the box top)
                        max_spd = 0.22 if cur_alt <= (BOX_HEIGHT_M + 0.65) else self.land_max_horiz_speed
                        raw_fwd = self.land_kp * dx_m + self.target_vel_fwd
                        raw_right = self.land_kp * dy_m + self.target_vel_right
                        forward = min(max_spd, max(-max_spd, raw_fwd))
                        right = min(max_spd, max(-max_spd, raw_right))
                        yaw_rate = 0.0

                        # Altitude-gated descent: never drop near the 1.5m box height unless centered within 12cm
                        safe_hover_alt = BOX_HEIGHT_M + 0.55
                        if cur_alt > safe_hover_alt:
                            if horiz_err <= 0.25:
                                down = self.land_descent_speed
                            elif horiz_err <= 0.45:
                                down = self.land_descent_speed * 0.45
                            else:
                                down = 0.0
                        else:
                            if horiz_err <= 0.12:
                                down = self.land_descent_speed * 0.85
                            else:
                                down = 0.0

                        near_box_top = cur_alt <= (BOX_HEIGHT_M + 0.20) and horiz_err <= 0.14
                        stalled_on_box = (
                            cur_alt <= (BOX_HEIGHT_M + 0.35)
                            and horiz_err <= 0.18
                            and abs(self.actual_vz) < self.touchdown_vz_threshold
                        )
                        if near_box_top or stalled_on_box:
                            if self.still_since is None:
                                self.still_since = now
                            elif (now - self.still_since) >= 0.25:
                                if self._set_fcu_mode('LAND'):
                                    self.final_land_sent = True
                                    self.landing_stage = 'TOUCHDOWN -> LAND'
                                    self.get_logger().info(
                                        f'Centered over box (err={horiz_err:.2f}m, alt={cur_alt:.2f}m) '
                                        '-> Switching ArduPilot to LAND mode.'
                                    )
                        else:
                            self.still_since = None
                    else:
                        self.vel_est_sample = None
                        if (now - self.last_seen_at) < 1.5:
                            forward = min(0.25, max(-0.25, self.target_vel_fwd))
                            right = min(0.25, max(-0.25, self.target_vel_right))
                            down = 0.0
                        else:
                            yaw_rate = self.search_yaw_rate
                            searching = True

        self.smoothed_range = distance

        if ready and not self.final_land_sent:
            self._send_velocity(forward, right, yaw_rate, down=down)
        elif self.fly and self._guided_armed(now) and self.sent_motion and not self.final_land_sent:
            self._send_velocity(0.0, 0.0, 0.0, down=0.0)

        if self.land_on_target:
            state = 'LANDING (SEARCHING)' if searching else f'LANDING ({self.landing_stage})'
        elif searching:
            state = 'SEARCHING'
        else:
            state = 'TRACKING' if (ready and confirmed) else ('WAITING' if self.fly else 'PREVIEW')

        target = ('Red box' if self.detector_mode == 'hsv' else f'ID {box.track_id}') if box else 'No target'
        range_label = f'{distance:.2f} m' if distance is not None else '-- m'
        status = f'{state} | {target} | {range_label}'
        if not self.land_on_target and ready and confirmed and distance is not None:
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
            color = (0, 165, 255) if self.land_on_target else (40, 255, 40)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        if self.land_on_target:
            cv2.drawMarker(
                annotated, (frame_w // 2, frame_h // 2), (0, 255, 255), cv2.MARKER_CROSS, 20, 2
            )
        cv2.putText(annotated, status, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 255, 40), 2)

        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out_msg.header = msg.header
        self.pub_annotated.publish(out_msg)

        if self.show_window:
            cv2.imshow('Iris follow (ROS 2)', annotated)
            cv2.waitKey(1)

    def stop_drone(self):
        self._set_gimbal_pitch_deg(0.0)
        if self.fly and self.sent_motion and self._guided_armed(time.monotonic()):
            self._send_velocity(0.0, 0.0, 0.0, down=0.0)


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