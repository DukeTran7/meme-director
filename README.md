# Meme Director

Ứng dụng nhận diện biểu cảm khuôn mặt real-time bằng **MediaPipe Face Mesh** và **OpenCV**, sau đó hiển thị ảnh meme tương ứng với 4 trạng thái: **Bình thường**, **Cười**, **Ngạc nhiên**, **Tức giận**.

Dự án hỗ trợ 2 chế độ chạy:
- **Web chia đôi màn hình** (`web_app.py`): 1 bên hiển thị kết quả meme, 1 bên hiển thị camera trực tiếp trên trình duyệt (không cần cài thêm thư viện ngoài).
- **Desktop OpenCV** (`main.py`): mở 2 cửa sổ riêng biệt `"Webcam"` và `"Emoji"`.

---

## Cấu trúc thư mục

```text
meme-director/
├── web_app.py             # HTTP server cho phiên bản web (stdlib + pipeline Python sẵn có)
├── web/
│   └── index.html         # Giao diện web chia đôi màn hình (Kết quả Meme | Camera)
├── main.py                # Phiên bản desktop chạy bằng cửa sổ OpenCV
├── config.py              # Cấu hình kích thước, ngưỡng phân loại, MediaPipe, debug
├── face_detector.py       # Khởi tạo MediaPipe Face Mesh và phát hiện landmarks
├── face_features.py       # Trích xuất tỷ lệ mở miệng, độ rộng miệng, khoảng cách lông mày
├── emotion_classifier.py  # Phân loại biểu cảm theo ngưỡng
├── meme_manager.py        # Nạp và resize ảnh meme cho bản desktop
├── memes/                 # Ảnh meme tương ứng từng biểu cảm
│   ├── normal.jpg
│   ├── smile.jpg
│   ├── surprise.jpg
│   └── angry.jpg
├── pyproject.toml         # Khai báo phiên bản Python và dependencies
├── uv.lock                # Lockfile (có thể đồng bộ lại bằng `uv lock`)
└── test.py                # Script thử nghiệm NumPy nhỏ
```

---

## Yêu cầu môi trường

- **Python**: `>=3.12, <3.13` (đang dùng môi trường ảo `.venv312`)
- **Thư viện chính** (đã khai báo trong `pyproject.toml`):
  - `mediapipe>=0.10.21,<0.11` (bắt buộc nhánh `0.10.x` vì `face_detector.py` dùng API `mp.solutions.face_mesh`)
  - `numpy>=1.26.4,<2`
  - `opencv-python>=4.11.0.86,<5`

Nếu cần tạo môi trường mới hoặc đồng bộ lại bằng `uv`:

```bash
uv lock
UV_PROJECT_ENVIRONMENT=.venv312 uv sync
```

---

## Cách chạy

### 1. Phiên bản Web (chia đôi màn hình)

```bash
.venv312/bin/python web_app.py
```

Sau đó mở trình duyệt tại:

```text
http://127.0.0.1:8000
```

Có thể đổi host/cổng bằng biến môi trường:

```bash
HOST=127.0.0.1 PORT=8080 .venv312/bin/python web_app.py
```

**Tính năng giao diện web:**
- Màn hình chia đôi **50/50** trên desktop (tự xếp dọc trên màn hình nhỏ).
- **Bên Kết quả Meme**: ảnh meme lớn, viền màu đổi theo cảm xúc và dải 4 trạng thái phía dưới.
- **Bên Camera**: webcam lật gương, khung nhận diện khuôn mặt + nhãn `Emotion`, hướng dẫn hiệu chỉnh và thanh debug (`open`, `width`, `brow`, `base_w`, `base_b`).
- **Điều khiển**:
  - **Bật / Tắt camera**
  - **Hiệu chỉnh (`C`)**: lưu trạng thái mặt bình thường làm mốc so sánh.
  - **Đặt lại (`R`)**: xoá mốc hiệu chỉnh.
  - **Làm mượt**: bầu chọn theo cửa sổ 3 frame để tránh nhấp nháy meme khi sát ngưỡng.
  - **Debug**: ẩn/hiện bounding box và các chỉ số khuôn mặt.
  - **⇄ Đổi bên**: đảo vị trí 2 panel Kết quả và Camera.

### 2. Phiên bản Desktop (OpenCV)

```bash
.venv312/bin/python main.py
```

- Nhấn **`c`** khi giữ mặt bình thường để hiệu chỉnh.
- Nhấn **`q`** để thoát và giải phóng webcam.

---

## Cách phân loại biểu cảm

`face_features.py` tính 3 tỷ lệ chuẩn hóa theo chiều cao khuôn mặt (landmark `10` → `152`):

| Chỉ số | Cặp landmark | Ý nghĩa |
|---|---|---|
| `mouth_open` | `13` – `14` | Độ mở miệng |
| `mouth_width` | `61` – `291` | Độ rộng miệng |
| `brow_distance` | `107` – `336` | Khoảng cách giữa hai đầu lông mày |

Thứ tự phân loại trong `emotion_classifier.py` (ngưỡng mặc định từ `config.py`):

1. `mouth_open > SURPRISE_THRESHOLD` (`0.14`) → **`surprise`** *(không cần hiệu chỉnh)*
2. `mouth_width > base_width * SMILE_FACTOR` (`1.10`) → **`smile`** *(cần hiệu chỉnh)*
3. `brow_distance < base_brow * ANGRY_FACTOR` (`0.92`) → **`angry`** *(cần hiệu chỉnh)*
4. Còn lại → **`normal`**

> **Mẹo tinh chỉnh:** Bật **Debug**, quan sát giá trị `open`, `width`, `brow` thực tế rồi chỉnh `SURPRISE_THRESHOLD`, `SMILE_FACTOR`, `ANGRY_FACTOR` trong `config.py`.

---

## API của `web_app.py`

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Phục vụ giao diện `web/index.html` |
| `GET` | `/health` | Kiểm tra trạng thái server (`{"status": "ok"}`) |
| `GET` | `/api/config` | Trả về kích thước khung hình, ngưỡng phân loại, `show_debug` và đường dẫn meme |
| `GET` | `/memes/<file>.jpg` | Phục vụ ảnh meme trong thư mục `memes/` |
| `POST` | `/api/analyze` | Nhận ảnh JPEG từ camera, tùy chọn header `X-Base-Width` và `X-Base-Brow`, trả về JSON gồm `detected`, `emotion`, `features`, `bbox` |

---

## Thay ảnh meme

Chỉ cần thay file ảnh cùng tên trong thư mục `memes/` (`normal.jpg`, `smile.jpg`, `surprise.jpg`, `angry.jpg`). Nếu thiếu ảnh, hệ thống sẽ tự tạo ảnh đen hiển thị đường dẫn file bị thiếu.

---

## Xử lý sự cố thường gặp

- **Lỗi `module 'mediapipe' has no attribute 'solutions'`**: đảm bảo đang chạy bằng `.venv312/bin/python` (MediaPipe `0.10.21`), không dùng Python 3.14 / MediaPipe `1.x`.
- **Trình duyệt không mở được webcam**: kiểm tra quyền Camera cho trình duyệt trong System Settings (macOS), đảm bảo mở bằng `http://127.0.0.1:8000` (hoặc `localhost`) và tắt các ứng dụng khác đang giữ webcam.
- **PyCharm báo sai interpreter**: đổi **Python Interpreter** sang `.venv312/bin/python` trong phần cài đặt dự án (thay cho interpreter `uv (meme-director)` cũ).
- **`uv.lock` chưa khớp `pyproject.toml`**: chạy `uv lock` nếu bạn quản lý dự án bằng `uv`.
