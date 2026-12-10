import math
from dataclasses import dataclass
import cv2
import numpy as np

MIN_AREA = 80
CAMSHIFT_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)


@dataclass(frozen=True)
class TrackedBox:
    track_id: int
    bounds: tuple[float, float, float, float]
    confidence: float


class TargetLock:
    """Mevcut hedefe öncelik verir ve yeni hedefi doğrular."""

    def __init__(self):
        self.track_id = None
        self.last_seen = -math.inf
        self.streak = 0

    def update(self, candidates, now):
        current = next((box for box in candidates if box.track_id == self.track_id), None)
        if current is None:
            self.streak = 0
            if not candidates or now - self.last_seen < 0.6:
                return None
            current = max(candidates, key=lambda box: box.confidence)
            self.track_id = current.track_id
        self.last_seen = now
        self.streak += 1
        return current


def red_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 225, 55), (10, 255, 255))
    high = cv2.inRange(hsv, (170, 225, 55), (179, 255, 255))
    return cv2.morphologyEx(
        cv2.bitwise_or(low, high), cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )


def detect_red_box(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or cv2.contourArea(contour) < MIN_AREA:
        return None
    bounds = cv2.boundingRect(contour)
    return bounds if min(bounds[2:]) >= 6 else None


def hsv_boxes(frame):
    bounds = detect_red_box(red_mask(frame))
    if bounds is None:
        return []
    x, y, width, height = bounds
    return [TrackedBox(1, (float(x), float(y), float(x + width), float(y + height)), 1.0)]


def yolo_boxes(model, frame, device):
    result = model.track(
        frame, tracker='bytetrack.yaml', persist=True, classes=[0], conf=0.1,
        device=device or None, verbose=False,
    )[0]
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    return [
        TrackedBox(track_id, tuple(bounds), confidence)
        for track_id, bounds, confidence in zip(
            boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(),
        )
    ]


class RedBoxTracker:
    def __init__(self):
        self.window = None

    def update(self, frame):
        mask = red_mask(frame)
        if self.window is not None:
            box, window = cv2.CamShift(mask, self.window, CAMSHIFT_CRITERIA)
            center, size, _ = box
            x, y, width, height = window
            support = cv2.countNonZero(mask[y:y + height, x:x + width]) if width and height else 0
            if min(size) >= 6 and support >= MIN_AREA:
                self.window = window
                return 'TRACKING', center, cv2.boxPoints(box).round().astype(np.int32)
            self.window = None

        bounds = detect_red_box(mask)
        if bounds is None:
            return 'SEARCHING', None, None
        x, y, width, height = bounds
        self.window = bounds
        center = (x + width / 2.0, y + height / 2.0)
        points = np.array(
            [(x, y), (x + width - 1, y), (x + width - 1, y + height - 1), (x, y + height - 1)],
            dtype=np.int32,
        )
        return 'DETECTED', center, points


def draw_tracking(frame, status, center, points):
    color = (0, 255, 0) if center is not None else (0, 200, 255)
    label = status
    if center is not None:
        cx, cy = map(round, center)
        cv2.polylines(frame, [points], True, color, 2)
        cv2.drawMarker(frame, (cx, cy), color, cv2.MARKER_CROSS, 12, 2)
        label = f'{status}  x={cx}  y={cy}'
    cv2.rectangle(frame, (0, 0), (340, 38), (25, 25, 25), -1)
    cv2.putText(frame, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
