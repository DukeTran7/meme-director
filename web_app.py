import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from config import (
    ANGRY_FACTOR,
    FRAME_H,
    FRAME_W,
    SHOW_DEBUG,
    SMILE_FACTOR,
    SURPRISE_THRESHOLD,
)
from emotion_classifier import classify_emotion
from face_detector import create_face_mesh, detect_face
from face_features import extract_features

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
MEMES_DIR = BASE_DIR / "memes"

MEME_FILES = {
    "normal": "normal.jpg",
    "smile": "smile.jpg",
    "surprise": "surprise.jpg",
    "angry": "angry.jpg",
}

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

face_mesh_lock = threading.Lock()
face_mesh = None


def parse_optional_float(value):
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        if not np.isfinite(parsed) or parsed <= 0:
            return None
        return parsed
    except ValueError:
        return None


def analyze_frame_bytes(image_bytes, base_width=None, base_brow=None):
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if frame is None:
        return None

    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with face_mesh_lock:
        landmarks = detect_face(face_mesh, rgb_frame)

    if landmarks is None:
        return {
            "detected": False,
            "emotion": "normal",
            "features": None,
            "bbox": None,
        }

    features = extract_features(landmarks)
    current_emotion = classify_emotion(features, base_width, base_brow)

    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    pad_x = 15 / FRAME_W
    pad_y = 15 / FRAME_H

    x_min = max(0.0, min(xs) - pad_x)
    x_max = min(1.0, max(xs) + pad_x)
    y_min = max(0.0, min(ys) - pad_y)
    y_max = min(1.0, max(ys) + pad_y)

    return {
        "detected": True,
        "emotion": current_emotion,
        "features": {
            "mouth_open": round(features["mouth_open"], 4),
            "mouth_width": round(features["mouth_width"], 4),
            "brow_distance": round(features["brow_distance"], 4),
        }
        if features is not None
        else None,
        "bbox": {
            "x": round(x_min, 4),
            "y": round(y_min, 4),
            "w": round(max(0.0, x_max - x_min), 4),
            "h": round(max(0.0, y_max - y_min), 4),
        },
    }


def make_missing_meme_jpeg(label):
    blank = np.zeros((450, 450, 3), dtype=np.uint8)
    cv2.putText(
        blank,
        f"Missing: {label}",
        (30, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    ok, encoded = cv2.imencode(".jpg", blank)
    return encoded.tobytes() if ok else b""


class MemeDirectorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Giữ terminal gọn gàng, chỉ log lỗi hoặc request không phải /api/analyze
        path = self.path.split("?", 1)[0]
        if path == "/api/analyze":
            return
        super().log_message(format, *args)

    def _send_bytes(self, status, body, content_type, cache_control="no-store"):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_path = WEB_DIR / "index.html"
            if not index_path.exists():
                self._send_json(404, {"error": "Không tìm thấy giao diện web/index.html"})
                return
            self._send_bytes(
                200,
                index_path.read_bytes(),
                "text/html; charset=utf-8",
                cache_control="no-cache",
            )
            return

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        if path == "/api/config":
            self._send_json(
                200,
                {
                    "frame_w": FRAME_W,
                    "frame_h": FRAME_H,
                    "show_debug": SHOW_DEBUG,
                    "thresholds": {
                        "surprise": SURPRISE_THRESHOLD,
                        "smile_factor": SMILE_FACTOR,
                        "angry_factor": ANGRY_FACTOR,
                    },
                    "memes": {k: f"/memes/{v}" for k, v in MEME_FILES.items()},
                },
            )
            return

        if path.startswith("/memes/"):
            filename = path[len("/memes/") :]
            if filename not in MEME_FILES.values():
                self._send_json(404, {"error": "Không tìm thấy ảnh meme"})
                return
            meme_path = MEMES_DIR / filename
            if meme_path.exists():
                self._send_bytes(
                    200,
                    meme_path.read_bytes(),
                    "image/jpeg",
                    cache_control="public, max-age=3600",
                )
            else:
                self._send_bytes(
                    200,
                    make_missing_meme_jpeg(filename),
                    "image/jpeg",
                    cache_control="no-store",
                )
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/analyze":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Content-Length không hợp lệ"})
            return

        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_json(400, {"error": "Kích thước khung hình không hợp lệ"})
            return

        image_bytes = self.rfile.read(content_length)
        query = parse_qs(parsed.query)

        base_width = parse_optional_float(
            self.headers.get("X-Base-Width") or query.get("base_width", [None])[0]
        )
        base_brow = parse_optional_float(
            self.headers.get("X-Base-Brow") or query.get("base_brow", [None])[0]
        )

        result = analyze_frame_bytes(image_bytes, base_width, base_brow)
        if result is None:
            self._send_json(400, {"error": "Không thể giải mã khung hình"})
            return

        self._send_json(200, result)


def main():
    global face_mesh

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))

    print("Đang khởi tạo MediaPipe Face Mesh...")
    face_mesh = create_face_mesh()

    server = ThreadingHTTPServer((host, port), MemeDirectorHandler)
    print(f"Meme Director Web đang chạy tại: http://{host}:{port}")
    print("Nhấn Ctrl+C để dừng server.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang dừng server...")
    finally:
        server.server_close()
        face_mesh.close()


if __name__ == "__main__":
    main()
