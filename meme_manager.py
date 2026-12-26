
import cv2
import numpy as np
import os

from config import MEME_SIZE


def load_memes():
    """Đọc toàn bộ ảnh meme."""

    meme_files = {
        "normal": "memes/normal.jpg",
        "smile": "memes/smile.jpg",
        "surprise": "memes/surprise.jpg",
        "angry": "memes/angry.jpg"
    }

    memes = {}

    for key, path in meme_files.items():

        img = cv2.imread(path) if os.path.exists(path) else None

        if img is not None:
            memes[key] = cv2.resize(img, MEME_SIZE)

        else:
            blank = np.zeros(
                (MEME_SIZE[1], MEME_SIZE[0], 3),
                dtype=np.uint8
            )

            cv2.putText(
                blank,
                f"Missing: {path}",
                (30, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            memes[key] = blank

    return memes
