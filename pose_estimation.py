"""
Privacy-Preserving Pose Estimation via MediaPipe PoseLandmarker.
Downloads the model automatically on first run.
"""

import os
import ssl
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from config import (
    POSE_MODEL_PATH, POSE_MODEL_URL, MODEL_DIR,
    FIXED_FRAMES, NUM_JOINTS,
)
from preprocessing import sample_frames

# Minimum valid model size in bytes (~13 MB expected)
_MIN_MODEL_SIZE = 5_000_000


def ensure_pose_model(force_redownload: bool = False) -> str:
    """Download the PoseLandmarker model if it does not exist or is corrupt."""
    if not force_redownload and os.path.exists(POSE_MODEL_PATH):
        sz = os.path.getsize(POSE_MODEL_PATH)
        if sz >= _MIN_MODEL_SIZE:
            return POSE_MODEL_PATH
        # File is too small — corrupt / partial download
        print(f"Model file is only {sz} bytes (expected >10 MB). Re-downloading...")
        os.remove(POSE_MODEL_PATH)

    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading pose_landmarker_full.task ...")

    # Try standard download first, then fallback with relaxed SSL
    try:
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
    except Exception:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            req = urllib.request.Request(POSE_MODEL_URL)
            with urllib.request.urlopen(req, context=ctx) as resp, \
                 open(POSE_MODEL_PATH, 'wb') as out_file:
                out_file.write(resp.read())
        except Exception as e:
            print(f"ERROR: Could not download pose model: {e}")
            print(f"Please download manually from:\n  {POSE_MODEL_URL}")
            print(f"and place it at:\n  {POSE_MODEL_PATH}")
            raise

    size = os.path.getsize(POSE_MODEL_PATH)
    if size < _MIN_MODEL_SIZE:
        raise RuntimeError(
            f"Downloaded model is only {size} bytes — likely corrupt. "
            f"Delete '{POSE_MODEL_PATH}' and try again, or download manually."
        )
    print(f"Model downloaded ({size / 1024 / 1024:.1f} MB).")
    return POSE_MODEL_PATH


def create_landmarker(model_path: str = None):
    """Create a reusable PoseLandmarker instance."""
    if model_path is None:
        model_path = ensure_pose_model()
    options = PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return PoseLandmarker.create_from_options(options)


# ── Single-frame keypoint extractor ──────────────────────────────────────────

def extract_pose_keypoints(frame_rgb: np.ndarray, landmarker) -> np.ndarray:
    """
    Parameters
    ----------
    frame_rgb  : H x W x 3 uint8 numpy array (RGB)
    landmarker : PoseLandmarker instance

    Returns
    -------
    (33, 4) float32 array  (x, y, z, visibility)
    — zeros if no pose detected.
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect(mp_image)

    if result.pose_landmarks and len(result.pose_landmarks) > 0:
        lms = result.pose_landmarks[0]  # first detected person
        kps = np.array(
            [[lm.x, lm.y, lm.z,
              lm.visibility if lm.visibility is not None else 1.0]
             for lm in lms],
            dtype=np.float32,
        )
        if kps.shape[0] < NUM_JOINTS:
            pad = np.zeros((NUM_JOINTS - kps.shape[0], 4), dtype=np.float32)
            kps = np.vstack([kps, pad])
        return kps[:NUM_JOINTS]
    else:
        return np.zeros((NUM_JOINTS, 4), dtype=np.float32)


# ── Full-video keypoint extractor ────────────────────────────────────────────

def extract_video_keypoints(video_path: str, landmarker=None):
    """
    Returns
    -------
    keypoints     : (FIXED_FRAMES, 33, 4) float32
    no_pose_ratio : float  — fraction of frames with no detection

    If *landmarker* is provided it will be reused (much faster).
    """
    frames_arr = sample_frames(video_path)  # (300, 480, 640, 3)
    keypoints = np.zeros((FIXED_FRAMES, NUM_JOINTS, 4), dtype=np.float32)
    no_pose_cnt = 0

    own_landmarker = landmarker is None
    if own_landmarker:
        model_path = ensure_pose_model()
        landmarker = create_landmarker(model_path)

    try:
        for t, frame in enumerate(frames_arr):
            frame_uint8 = (frame * 255).astype(np.uint8)
            frame_rgb = cv2.cvtColor(frame_uint8, cv2.COLOR_BGR2RGB)
            kps = extract_pose_keypoints(frame_rgb, landmarker)
            keypoints[t] = kps
            if np.all(kps == 0):
                no_pose_cnt += 1
    finally:
        if own_landmarker:
            landmarker.close()

    no_pose_ratio = no_pose_cnt / FIXED_FRAMES
    return keypoints, no_pose_ratio
