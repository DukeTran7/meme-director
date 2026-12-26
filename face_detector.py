
import mediapipe as mp

from config import (
    MAX_NUM_FACES,
    REFINE_LANDMARKS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE
)


def create_face_mesh():
    """Khởi tạo đối tượng MediaPipe Face Mesh."""

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=MAX_NUM_FACES,
        refine_landmarks=REFINE_LANDMARKS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    )

    return face_mesh


def detect_face(face_mesh, rgb_frame):
    """Phát hiện khuôn mặt và trả về landmarks."""

    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        return landmarks

    return None
