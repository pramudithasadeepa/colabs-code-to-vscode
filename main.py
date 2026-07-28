"""
main.py  --  ST-GCN Violence Detection Pipeline
================================================
Single entry point that runs the full pipeline end-to-end:

  1. Verify dataset structure
  2. Explore class balance + save sample frames
  3. Build & save adjacency matrices
  4. Extract features (pose keypoints -> ST-GCN tensors)
  5. Train the ST-GCN model (50 epochs)
  6. Evaluate on test set
  7. Generate visualisations & final report

Usage
-----
    python main.py                # run everything
    python main.py --skip-extract # skip feature extraction (reuse saved tensors)
    python main.py --eval-only    # only run evaluation (model must exist)
"""

import argparse
import os
import sys
import random

import numpy as np
import torch
import cv2
import mediapipe
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy
import sklearn
import seaborn

from config import (
    DATASET_DIR, OUTPUT_DIR, CLASSES, SPLITS, SEED, VIDEO_EXTS
)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_dataset():
    """Print dataset structure and class counts."""
    print("\nDataset Structure Verification:")
    for split in SPLITS:
        for cls in CLASSES:
            folder = os.path.join(DATASET_DIR, split, cls)
            if os.path.exists(folder):
                count = len([f for f in os.listdir(folder)
                             if f.lower().endswith(VIDEO_EXTS)])
                print(f"  {split}/{cls}: {count} videos")
            else:
                print(f"  WARNING -- MISSING: {split}/{cls}")


def print_versions():
    print("\nLibrary Versions:")
    print(f"  Python       : {sys.version.split()[0]}")
    print(f"  NumPy        : {np.__version__}")
    print(f"  PyTorch      : {torch.__version__}")
    print(f"  OpenCV       : {cv2.__version__}")
    print(f"  MediaPipe    : {mediapipe.__version__}")
    print(f"  Matplotlib   : {matplotlib.__version__}")
    print(f"  Scikit-learn : {sklearn.__version__}")
    print(f"  Seaborn      : {seaborn.__version__}")
    print(f"  SciPy        : {scipy.__version__}")
    print(f"\n  GPU Available: {torch.cuda.is_available()}")


def explore_dataset():
    """Print class balance and save sample frames."""
    from preprocessing import get_video_files

    print("\nDataset Balance Report:")
    print(f"{'Split':<8} {'Class':<12} {'Count':<8} {'Percentage'}")
    print("-" * 42)

    for split in SPLITS:
        total = 0
        counts = {}
        for cls in CLASSES:
            folder = os.path.join(DATASET_DIR, split, cls)
            files = get_video_files(folder)
            counts[cls] = len(files)
            total += len(files)
        for cls in CLASSES:
            pct = (counts[cls] / total * 100) if total > 0 else 0
            print(f"{split:<8} {cls:<12} {counts[cls]:<8} {pct:.1f}%")
        print(f"{'':8} {'TOTAL':<12} {total:<8} 100.0%")
        print("-" * 42)

    # Save one sample frame per class
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle("Sample Frames -- One per Class", fontsize=14,
                 fontweight='bold')

    for ax, cls in zip(axes, CLASSES):
        folder = os.path.join(DATASET_DIR, 'train', cls)
        videos = get_video_files(folder)
        if videos:
            vid_path = os.path.join(folder, videos[0])
            cap = cv2.VideoCapture(vid_path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(cls, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'sample_frames.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Exploration complete -- sample_frames.png saved.")


def main():
    parser = argparse.ArgumentParser(
        description="ST-GCN Violence Detection Pipeline")
    parser.add_argument('--skip-extract', action='store_true',
                        help='Skip feature extraction (reuse saved tensors)')
    parser.add_argument('--eval-only', action='store_true',
                        help='Only run evaluation (model must exist)')
    args = parser.parse_args()

    set_seed()

    # ── Step 1-2: Setup & Exploration ────────────────────────────────────────
    if not args.eval_only:
        print_versions()
        verify_dataset()
        explore_dataset()

    # ── Step 3: Graph definition ─────────────────────────────────────────────
    from graph import build_adjacency_matrix, save_adjacency
    A = build_adjacency_matrix()
    save_adjacency(A)

    if not args.eval_only:
        # ── Step 4: Feature extraction ───────────────────────────────────────
        if not args.skip_extract:
            from feature_extraction import process_split
            process_split('train')
            process_split('test')
        else:
            print("\nSkipping feature extraction (--skip-extract).")

        # ── Step 5: Training ─────────────────────────────────────────────────
        from train import train_model
        model, best_acc = train_model()

    # ── Step 6-7: Evaluation & Visualisation ─────────────────────────────────
    from evaluate import evaluate_on_test_set, generate_visualisations
    from model import STGCN
    from config import NUM_CLASSES, ADJACENCY_PATH

    true_labels, pred_labels, overall_acc = evaluate_on_test_set()

    # Load model for param count in report
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    report_model = STGCN(num_classes=NUM_CLASSES).to(device)
    report_model.load_state_dict(
        torch.load(os.path.join(OUTPUT_DIR, 'best_stgcn_model.pth'),
                    map_location=device, weights_only=True)
    )

    generate_visualisations(true_labels, pred_labels, overall_acc,
                            report_model)
    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
