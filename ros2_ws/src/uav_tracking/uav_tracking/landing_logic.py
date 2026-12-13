"""Pure-Python landing-on-target logic (no ROS required).

Three parts:
  1. TargetEstimator : estimates the target's WORLD-frame position and velocity
     (alpha-beta filter). The estimate keeps extrapolating for a short time
     even when the camera loses the target.
  2. LandingPlanner  : computes the velocity the drone should fly.
        velocity = target_velocity (feed-forward) + kp * position_error
     Altitude strategy: hold a high altitude while tracking (box fully visible),
     then dive straight down once the error is small and stable.
  3. box_offset_m    : converts a camera pixel box into metres relative to the drone body.
"""
import math

BOX_HEIGHT_M = 1.5
CAMERA_HFOV = 2.0
BOX_WIDTH_M = 0.7


def box_offset_m(bounds, frame_w, frame_h, h_above, roll, pitch):
    """How many metres the box centre is in FRONT of (dx) and to the RIGHT of (dy) the drone.

    The camera looks down: the top of the image is the front of the drone.
    Returns None if the box touches the image border (only partly visible).
    """
    x1, y1, x2, y2 = bounds
    if x1 < 3 or y1 < 3 or x2 > frame_w - 3 or y2 > frame_h - 3:
        return None
    focal_px = frame_w / (2.0 * math.tan(CAMERA_HFOV / 2.0))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    dx = ((frame_h / 2.0 - cy) / focal_px) * h_above
    dy = ((cx - frame_w / 2.0) / focal_px) * h_above
    # compensate for drone roll/pitch
    dx += h_above * math.tan(max(-0.25, min(0.25, pitch)))
    dy -= h_above * math.tan(max(-0.25, min(0.25, roll)))
    return dx, dy


def frame_covered(bounds, frame_w, frame_h, m=6.0):
    """If the red box reaches ALL four image borders, the drone is right above the box
    (at low altitude the camera only sees the top face of the box)."""
    if bounds is None:
        return False
    x1, y1, x2, y2 = bounds
    return x1 < m and y1 < m and x2 > frame_w - m and y2 > frame_h - m


def body_to_world(dx, dy, yaw):
    """Body (forward, right) -> world (east, north). yaw: ENU, radians (east = 0, CCW positive)."""
    c, s = math.cos(yaw), math.sin(yaw)
    east = dx * c + dy * s
    north = dx * s - dy * c
    return east, north


def world_to_body(east, north, yaw):
    """World (east, north) -> body (forward, right)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return east * c + north * s, east * s - north * c


class TargetEstimator:
    """World-frame position + velocity estimate (alpha-beta filter)."""

    def __init__(self, alpha=0.4, beta=0.08, max_speed=1.1, gate_m=1.0):
        self.alpha = alpha
        self.beta = beta
        self.max_speed = max_speed
        self.gate_m = gate_m
        self.reset()

    def reset(self):
        self.pos = None          # [east, north]
        self.vel = [0.0, 0.0]
        self.t = None
        self.last_meas_t = None
        self.rejects = 0

    @property
    def initialised(self):
        return self.pos is not None

    def predict(self, now):
        if self.pos is None:
            return
        stale = 0.0 if self.last_meas_t is None else now - self.last_meas_t
        fade = max(0.0, min(1.0, 1.0 - (stale - 0.5) / 2.5))   # slowly stop extrapolating if the target has not been seen for a while
        dt = max(0.0, min(0.5, now - self.t))
        self.pos[0] += self.vel[0] * dt * fade
        self.pos[1] += self.vel[1] * dt * fade
        self.t = now

    def update(self, now, meas_e, meas_n):
        if self.pos is None:
            self.pos = [meas_e, meas_n]
            self.vel = [0.0, 0.0]
            self.t = now
            self.last_meas_t = now
            return True
        dt = max(1e-2, now - self.last_meas_t)   # time between two MEASUREMENTS
        self.predict(now)
        re = meas_e - self.pos[0]
        rn = meas_n - self.pos[1]
        if math.hypot(re, rn) > self.gate_m:
            self.rejects += 1
            if self.rejects >= 5:      # target really jumped -> restart the estimate
                self.reset()
                return self.update(now, meas_e, meas_n)
            return False
        self.rejects = 0
        self.pos[0] += self.alpha * re
        self.pos[1] += self.alpha * rn
        self.vel[0] += self.beta * re / dt
        self.vel[1] += self.beta * rn / dt
        sp = math.hypot(*self.vel)
        if sp > self.max_speed:
            k = self.max_speed / sp
            self.vel[0] *= k
            self.vel[1] *= k
        self.last_meas_t = now
        return True

    def stale_sec(self, now):
        return math.inf if self.last_meas_t is None else now - self.last_meas_t


class LandingPlanner:
    """Estimator + velocity/altitude command. Produces world (east, north) velocity and vertical speed."""

    def __init__(self, kp=0.8, lead_sec=0.3, max_speed=1.3, acc_limit=1.5, descent_speed=0.35,
                 climb_speed=0.6, approach_alt=3.8,
                 lost_climb_sec=3.5, final_speed=0.30, dive_speed=0.70, dive_enter_err=0.40,
                 dive_abort_err=0.80, stable_sec=0.5, hover_alt=3.2, box_height=BOX_HEIGHT_M):
        self.kp = kp
        self.acc_limit = acc_limit
        self.cmd_prev = (0.0, 0.0)
        self.cmd_t = None
        self.lead = lead_sec
        self.max_speed = max_speed
        self.descent_speed = descent_speed
        self.climb_speed = climb_speed
        self.approach_alt = approach_alt
        self.final_speed = final_speed
        self.dive_enter_err = dive_enter_err
        self.stable_sec = stable_sec
        self.hover_alt = hover_alt
        self.stable_since = None
        self.dive_abort_err = dive_abort_err
        self.dive_speed = dive_speed
        self.diving = False
        self.lost_climb_sec = lost_climb_sec
        self.box_height = box_height
        self.est = TargetEstimator()

    def reset(self):
        self.est.reset()
        self.diving = False
        self.stable_since = None
        self.cmd_prev = (0.0, 0.0)
        self.cmd_t = None

    def climb_phase(self, alt):
        """First stage: NO horizontal motion, climb to a safe altitude first."""
        done = alt >= self.approach_alt - 0.15
        up = 0.0 if done else min(0.8, max(0.25, 0.6 * (self.approach_alt - alt)))
        return done, up

    def step(self, now, alt, drone_e, drone_n, meas_world, covered=False):
        """Command for one camera frame.

        meas_world: (east, north) or None (target not seen / only partly visible)
        Returns: dict(ve, vn, up, err, stale, near, floor, diving)
        """
        est = self.est
        est.predict(now)
        if meas_world is not None:
            est.update(now, meas_world[0], meas_world[1])
        stale = est.stale_sec(now)

        if not est.initialised:
            return dict(ve=0.0, vn=0.0, up=0.0, err=math.inf, stale=stale, near=False, floor=self.approach_alt, diving=False)

        # predicted target position a short time ahead (compensates drone/vision lag)
        vx, vy = est.vel
        if math.hypot(vx, vy) < 0.15:       # dead band: a tiny velocity is noise (treat the target as stationary)
            vx = vy = 0.0
        pe = est.pos[0] + vx * self.lead
        pn = est.pos[1] + vy * self.lead
        ee, en = pe - drone_e, pn - drone_n
        err = math.hypot(ee, en)

        lost = stale > self.lost_climb_sec
        vel_scale = 1.0 if stale < 0.25 else max(0.0, 1.0 - (stale - 0.25) / 0.9)  # do not trust the velocity if the target has not been seen for a while
        ve = vel_scale * vx + self.kp * ee
        vn = vel_scale * vy + self.kp * en
        sp = math.hypot(ve, vn)
        if sp > self.max_speed:
            ve *= self.max_speed / sp
            vn *= self.max_speed / sp

        # acceleration limit: avoid sudden command jumps (the drone would tilt and shake the camera)
        if self.cmd_t is not None:
            dtc = max(1e-3, min(0.3, now - self.cmd_t))
            lim = self.acc_limit * dtc
            ve = self.cmd_prev[0] + max(-lim, min(lim, ve - self.cmd_prev[0]))
            vn = self.cmd_prev[1] + max(-lim, min(lim, vn - self.cmd_prev[1]))
        self.cmd_prev, self.cmd_t = (ve, vn), now

        # --- altitude strategy ------------------------------------------------
        # Track at a high altitude (the box is fully visible there); once the error is
        # small and STABLE, dive straight down. In the last ~0.4 m the camera can no
        # longer see the whole box, so the drone relies on the estimate ("blind dive").
        top = self.box_height
        if self.diving:
            if not covered and (err > self.dive_abort_err or stale > 1.5 or lost):
                self.diving = False
                self.stable_since = None
        else:
            if err <= self.dive_enter_err and stale < 0.3:
                if self.stable_since is None:
                    self.stable_since = now
                elif now - self.stable_since >= self.stable_sec:
                    self.diving = True
            else:
                self.stable_since = None

        if self.diving:
            floor = top - 0.05
        else:
            floor = self.hover_alt
        floor = min(floor, self.approach_alt)
        if lost:
            floor = self.approach_alt
        gap = alt - floor
        if gap > 0.06:
            v_des = self.descent_speed if alt > top + 0.8 else (self.final_speed if not self.diving else (self.dive_speed if alt > top + 0.3 else 0.4))
            up = -min(v_des, max(0.08, 1.0 * gap))
        elif gap < -0.40:                       # only climb when clearly too low (avoids jitter)
            up = min(0.35, 0.5 * (-gap))
        else:
            up = 0.0

        near = (alt <= top + 0.12) and err <= 0.30 and stale < 1.0 and (covered or stale < 0.25)
        if covered and alt <= top + 0.40:      # image fully red = we are right above the box (the error estimate is unreliable while blind)
            near = True
        return dict(ve=ve, vn=vn, up=up, err=err, stale=stale, near=near, floor=floor, diving=self.diving)