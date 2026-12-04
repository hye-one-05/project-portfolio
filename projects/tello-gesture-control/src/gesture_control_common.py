"""Tello 손 제스처 제어에 사용하는 좌표 계산과 화면 표시 함수."""

from collections import deque

import cv2
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def point2(landmark):
    return np.array([landmark.x, landmark.y], dtype=float)


def distance2(a, b):
    return float(np.linalg.norm(point2(a) - point2(b)))


def angle2(a, b, c):
    ba, bc = point2(a) - point2(b), point2(c) - point2(b)
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator < 1e-8:
        return 0.0
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def four_finger_states(landmarks):
    wrist = point2(landmarks[0])
    states = []
    for tip, pip in zip((8, 12, 16, 20), (6, 10, 14, 18)):
        tip_distance = np.linalg.norm(point2(landmarks[tip]) - wrist)
        pip_distance = np.linalg.norm(point2(landmarks[pip]) - wrist)
        states.append(tip_distance > pip_distance * 1.10)
    return states


def index_direction(landmarks, axis_dominance=1.20):
    index, middle, ring, pinky = four_finger_states(landmarks)
    if not index or middle or ring or pinky:
        return None
    dx, dy = point2(landmarks[8]) - point2(landmarks[6])
    if abs(dx) > abs(dy) * axis_dominance:
        return "RIGHT" if dx > 0 else "LEFT"
    if abs(dy) > abs(dx) * axis_dominance:
        return "DOWN" if dy > 0 else "UP"
    return None


def thumb_rotation(landmarks):
    if any(four_finger_states(landmarks)):
        return None
    thumb_angle = (
        angle2(landmarks[1], landmarks[2], landmarks[3])
        + angle2(landmarks[2], landmarks[3], landmarks[4])
    ) / 2
    if thumb_angle < 145:
        return None
    dx, dy = point2(landmarks[4]) - point2(landmarks[2])
    if abs(dx) > abs(dy) * 1.15:
        return "ROTATE_RIGHT" if dx > 0 else "ROTATE_LEFT"
    return None


def robust_hand_scale(landmarks):
    palm_width = distance2(landmarks[5], landmarks[17])
    palm_height = distance2(landmarks[0], landmarks[9])
    points = np.array([(p.x, p.y) for p in landmarks])
    bbox_diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    return 0.45 * palm_width + 0.30 * palm_height + 0.25 * bbox_diagonal


def update_motion_history(history, now, hand_scale, window_seconds=0.80):
    history.append((now, float(np.log(max(hand_scale, 1e-6)))))
    while history and now - history[0][0] > window_seconds:
        history.popleft()


def scale_velocity(history, minimum_span=0.35):
    if len(history) < 5:
        return 0.0
    times = np.array([item[0] for item in history], dtype=float)
    values = np.array([item[1] for item in history], dtype=float)
    times -= times[0]
    if times[-1] < minimum_span:
        return 0.0
    return float(np.polyfit(times, values, 1)[0])


def horizontal_palm_score(world_landmarks):
    if not world_landmarks:
        return 0.0
    wrist = np.array([world_landmarks[0].x, world_landmarks[0].y, world_landmarks[0].z])
    index_base = np.array([world_landmarks[5].x, world_landmarks[5].y, world_landmarks[5].z])
    pinky_base = np.array([world_landmarks[17].x, world_landmarks[17].y, world_landmarks[17].z])
    normal = np.cross(index_base - wrist, pinky_base - wrist)
    length = np.linalg.norm(normal)
    return 0.0 if length < 1e-8 else float(abs(normal[1]) / length)


def motion_amount(gray_small, previous_gray):
    if previous_gray is None:
        return 100.0
    return float(cv2.absdiff(gray_small, previous_gray).mean())


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    pixels = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pixels[start], pixels[end], (40, 210, 255), 2)
    for point in pixels:
        cv2.circle(frame, point, 4, (0, 255, 0), -1)


def draw_arrow(frame, action):
    height, width = frame.shape[:2]
    center = np.array([width // 2, height // 2])
    vectors = {
        "UP": (0, -100), "DOWN": (0, 100),
        "LEFT": (-120, 0), "RIGHT": (120, 0),
    }
    if action in vectors:
        target = center + np.array(vectors[action])
        cv2.arrowedLine(frame, tuple(center), tuple(target), (0, 255, 0), 8, tipLength=0.25)
    elif action == "ROTATE_LEFT":
        cv2.ellipse(frame, tuple(center), (90, 90), 0, 35, 310, (255, 160, 0), 7)
    elif action == "ROTATE_RIGHT":
        cv2.ellipse(frame, tuple(center), (90, 90), 0, 230, 505, (255, 160, 0), 7)
    elif action == "FORWARD":
        cv2.circle(frame, tuple(center), 65, (0, 255, 0), 5)
        cv2.circle(frame, tuple(center), 105, (0, 255, 0), 4)
    elif action == "BACKWARD":
        cv2.circle(frame, tuple(center), 110, (0, 180, 255), 5)
        cv2.arrowedLine(frame, (center[0], center[1] + 100), tuple(center), (0, 180, 255), 6)
    elif action == "HOVER":
        cv2.circle(frame, tuple(center), 18, (255, 180, 0), -1)


def draw_hold_bar(frame, progress, label):
    x, y, width, height = 20, 300, 300, 22
    cv2.rectangle(frame, (x, y), (x + width, y + height), (100, 100, 100), 2)
    cv2.rectangle(frame, (x, y), (x + int(width * np.clip(progress, 0, 1)), y + height), (0, 255, 255), -1)
    cv2.putText(frame, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def stable_value(history: deque, value, required_frames):
    history.append(value)
    return len(history) == required_frames and len(set(history)) == 1
