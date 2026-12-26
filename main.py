
import cv2

from config import FRAME_W, FRAME_H, SHOW_DEBUG
from face_detector import create_face_mesh, detect_face
from face_features import extract_features
from emotion_classifier import classify_emotion
from meme_manager import load_memes


def main():

    # Khởi tạo MediaPipe
    face_mesh = create_face_mesh()

    # Nạp ảnh meme
    memes = load_memes()

    # Mở webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Không thể mở webcam.")
        face_mesh.close()
        return

    # Biến hiệu chỉnh
    base_width = None
    base_brow = None

    try:
        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                print("Không thể đọc webcam.")
                break

            # Tiền xử lý ảnh
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Phát hiện khuôn mặt
            landmarks = detect_face(face_mesh, rgb_frame)

            current_emotion = "normal"
            features = None

            if landmarks is not None:

                # Trích xuất đặc trưng
                features = extract_features(landmarks)

                # Phân loại biểu cảm
                current_emotion = classify_emotion(
                    features,
                    base_width,
                    base_brow
                )

                # Vẽ khung khuôn mặt
                if features is not None:

                    xs = [int(lm.x * FRAME_W) for lm in landmarks]
                    ys = [int(lm.y * FRAME_H) for lm in landmarks]

                    x_min = max(0, min(xs) - 15)
                    x_max = min(FRAME_W, max(xs) + 15)

                    y_min = max(0, min(ys) - 15)
                    y_max = min(FRAME_H, max(ys) + 15)

                    cv2.rectangle(
                        frame,
                        (x_min, y_min),
                        (x_max, y_max),
                        (0, 255, 180),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Emotion: {current_emotion}",
                        (x_min, max(25, y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 180),
                        2
                    )

                    if SHOW_DEBUG:
                        debug_text = (
                            f"open={features['mouth_open']:.3f} "
                            f"width={features['mouth_width']:.3f} "
                            f"brow={features['brow_distance']:.3f}"
                        )

                        cv2.putText(
                            frame,
                            debug_text,
                            (10, FRAME_H - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2
                        )

            # Hướng dẫn hiệu chỉnh
            if base_width is None:
                cv2.putText(
                    frame,
                    "Giu mat binh thuong, nhan 'c'",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            # Hiển thị
            cv2.imshow("Webcam", frame)
            cv2.imshow("Emoji", memes[current_emotion])

            # Nhận phím bấm
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c') and features is not None:
                base_width = features["mouth_width"]
                base_brow = features["brow_distance"]

                print(
                    f"Da hieu chinh: width={base_width:.3f}, "
                    f"brow={base_brow:.3f}"
                )

            elif key == ord('q'):
                break

    finally:
        cap.release()
        face_mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
