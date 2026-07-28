"""
Configuration — all paths and hyperparameters in one place.
"""

import os

# ============================================
# 1. PATHS 
# ============================================
DATASET_DIR = r"D:\dataset_new\full dataset\dataset - 1"  # ⬅️ UPDATE THIS

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
POSE_MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_full.task")
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/"
    "pose_landmarker_full.task"
)

ADJACENCY_PATH = os.path.join(OUTPUT_DIR, "adjacency.npy")

# ============================================
# 2. CLASSES - 7 classes 
# ============================================
CLASSES = [
    "Fighting",
    "Shooting",
    "StabbingWeaponAttacks",  
    "Explosions",
    "Riot",                    
    "Theft",
    "Normal"
]

LABEL_MAP = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)  # 7

# ============================================
# 3. DATASET SPLITS
# ============================================
SPLITS = ["train", "test"]
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

# ============================================
# 4. PREPROCESSING
# ============================================
FIXED_FRAMES = 300
TARGET_FPS = 10
FRAME_H = 480
FRAME_W = 640
NUM_JOINTS = 33

# ============================================
# 5. TRAINING HYPERPARAMETERS
# ============================================
SEED = 42
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
LR_STEP_SIZE = 10
LR_GAMMA = 0.1
DROPOUT = 0.5
IN_CHANNELS = 3

# ============================================
# 6. PRINT CONFIGURATION 
# ============================================
# print("\n" + "="*60)
# print("📊 CONFIGURATION SUMMARY")
# print("="*60)
# print(f"📁 Dataset Path    : {DATASET_DIR}")
# print(f"📁 Output Path     : {OUTPUT_DIR}")
# print(f"📂 Classes         : {CLASSES}")
# print(f"🔢 Number Classes  : {NUM_CLASSES}")
# print(f"📂 Splits          : {SPLITS}")
# print("="*60 + "\n")