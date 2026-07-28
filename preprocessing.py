"""
Frame Preprocessing & Normalization
- Resize, denoise, CLAHE illumination correction, normalize
- Sample frames at a fixed FPS, pad/truncate to FIXED_FRAMES
"""

import os
import cv2
import numpy as np

from config import (
    FIXED_FRAMES, TARGET_FPS, FRAME_H, FRAME_W, VIDEO_EXTS
)


def get_video_files(folder: str) -> list[str]:
    """Return video filenames in *folder* that match known extensions."""
    return [f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTS)]


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Resize, denoise, CLAHE illumination correction, normalize to [0,1]."""
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    frame = frame.astype(np.float32) / 255.0
    return frame


def sample_frames(video_path: str, fps: int = TARGET_FPS) -> np.ndarray:
    """
    Sample frames at a fixed fps, pad/truncate to FIXED_FRAMES.

    Returns
    -------
    np.ndarray of shape (FIXED_FRAMES, FRAME_H, FRAME_W, 3), dtype float32
    """
    cap = cv2.VideoCapture(video_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 0:
        orig_fps = 30.0
    interval = max(1, round(orig_fps / fps))

    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < FIXED_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % interval == 0:
            frames.append(preprocess_frame(frame))
        idx += 1
    cap.release()

    # Truncate
    frames = frames[:FIXED_FRAMES]

    # Pad with zeros
    zero = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.float32)
    while len(frames) < FIXED_FRAMES:
        frames.append(zero)

    return np.stack(frames, axis=0)  # (300, 480, 640, 3)
