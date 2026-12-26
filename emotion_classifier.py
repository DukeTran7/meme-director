
from config import (
    SURPRISE_THRESHOLD,
    SMILE_FACTOR,
    ANGRY_FACTOR
)


def classify_emotion(features, base_width, base_brow):
    """Phân loại biểu cảm khuôn mặt."""

    if features is None:
        return "normal"

    mouth_open = features["mouth_open"]
    mouth_width = features["mouth_width"]
    brow_distance = features["brow_distance"]

    current_emotion = "normal"

    if mouth_open > SURPRISE_THRESHOLD:
        current_emotion = "surprise"

    elif base_width is not None and base_brow is not None:

        if mouth_width > base_width * SMILE_FACTOR:
            current_emotion = "smile"

        elif brow_distance < base_brow * ANGRY_FACTOR:
            current_emotion = "angry"

    return current_emotion
