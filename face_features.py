
import math

from config import FRAME_W, FRAME_H


def get_distance(p1, p2):
    """Tính khoảng cách Euclid giữa hai landmarks."""

    return math.hypot(
        (p1.x - p2.x) * FRAME_W,
        (p1.y - p2.y) * FRAME_H
    )


def extract_features(landmarks):
    """Tính các tỷ lệ đặc trưng khuôn mặt."""

    upper_lip = landmarks[13]
    lower_lip = landmarks[14]

    left_mouth = landmarks[61]
    right_mouth = landmarks[291]

    left_brow = landmarks[107]
    right_brow = landmarks[336]

    face_top = landmarks[10]
    face_bottom = landmarks[152]

    face_height = get_distance(face_top, face_bottom)

    if face_height <= 0:
        return None

    mouth_open_ratio = (
        get_distance(upper_lip, lower_lip) / face_height
    )

    mouth_width_ratio = (
        get_distance(left_mouth, right_mouth) / face_height
    )

    brow_distance_ratio = (
        get_distance(left_brow, right_brow) / face_height
    )

    return {
        "mouth_open": mouth_open_ratio,
        "mouth_width": mouth_width_ratio,
        "brow_distance": brow_distance_ratio
    }
