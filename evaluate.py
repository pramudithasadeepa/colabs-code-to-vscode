"""
7-Class Prediction on Test Set, Accuracy Report, and Visualisations.
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import (
    OUTPUT_DIR, ADJACENCY_PATH, DATASET_DIR,
    CLASSES, LABEL_MAP, NUM_CLASSES, NUM_JOINTS,
)
from model import STGCN
from preprocessing import get_video_files
from pose_estimation import extract_video_keypoints
from graph import SKELETON_EDGES

CLASS_NAMES = CLASSES


def evaluate_on_test_set():
    """Evaluate the best saved model on the test split."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    A_tensor = torch.from_numpy(np.load(ADJACENCY_PATH)).float().to(device)
    model = STGCN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(
        torch.load(os.path.join(OUTPUT_DIR, 'best_stgcn_model.pth'),
                    map_location=device, weights_only=True)
    )
    model.eval()

    test_X = torch.load(os.path.join(OUTPUT_DIR, 'test_tensors.pt'),
                        weights_only=True)
    test_y = torch.tensor(
        np.load(os.path.join(OUTPUT_DIR, 'test_labels.npy')),
        dtype=torch.long,
    )
    loader = DataLoader(TensorDataset(test_X, test_y), batch_size=4,
                        shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b = X_b.to(device)
            logits = model(X_b, A_tensor)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(y_b.tolist())

    # Per-sample results
    print(f"\n{'Index':<6} {'True Label':<14} {'Predicted':<14} {'Result'}")
    print("-" * 52)
    for i, (t, p) in enumerate(zip(all_labels, all_preds)):
        mark = "Correct" if t == p else "Wrong"
        print(f"{i:<6} {CLASS_NAMES[t]:<14} {CLASS_NAMES[p]:<14} {mark}")

    # Per-class summary
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    for t, p in zip(all_labels, all_preds):
        class_total[t] += 1
        if t == p:
            class_correct[t] += 1

    total_c = sum(class_correct)
    total_n = sum(class_total)
    overall_acc = total_c / total_n * 100 if total_n > 0 else 0

    print("\n==========================================")
    print("  ST-GCN 7-Class Violence Detection Result")  # ⬅️ CHANGE THIS (5 -> 7)
    print("==========================================")
    for i, name in enumerate(CLASS_NAMES):
        c, n = class_correct[i], class_total[i]
        acc = c / n * 100 if n > 0 else 0
        print(f"  {name:<12} {c}/{n:<10}  {acc:.1f}%")
    print("------------------------------------------")
    print(f"  {'Overall':<12} {total_c}/{total_n:<10}  {overall_acc:.1f}%")
    print("==========================================\n")

    return all_labels, all_preds, overall_acc


def generate_visualisations(true_labels, pred_labels, overall_acc, model):
    """Accuracy bar chart, confusion matrix, skeleton panel, final report."""
    COLORS = ['#E74C3C', '#E67E22', '#2ECC71', '#3498DB', '#9B59B6', '#F1C40F', '#1ABC9C']  # ⬅️ CHANGE THIS (5 -> 7 colors)

    # 1. Accuracy bar chart
    class_acc = []
    for i in range(NUM_CLASSES):
        c = sum(1 for t, p in zip(true_labels, pred_labels) if t == i and p == i)
        n = sum(1 for t in true_labels if t == i)
        class_acc.append(c / n * 100 if n > 0 else 0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(CLASS_NAMES, class_acc, color=COLORS,
                   edgecolor='black', height=0.5)
    ax.axvline(overall_acc, color='black', linestyle='--', linewidth=2,
               label=f'Overall: {overall_acc:.1f}%')
    ax.set_xlabel('Accuracy (%)', fontsize=12)
    ax.set_title('Per-Class Accuracy -- ST-GCN Violence Detection',  # ⬅️ CHANGE THIS (7-Class)
                 fontsize=14, fontweight='bold')
    ax.set_xlim(0, 110)
    for bar, v in zip(bars, class_acc):
        ax.text(v + 1, bar.get_y() + bar.get_height() / 2,
                f'{v:.1f}%', va='center', fontweight='bold')
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'accuracy_chart.png'), dpi=150)
    plt.close()

    # 2. Confusion Matrix
    cm = confusion_matrix(true_labels, pred_labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()

    # 3. Skeleton sample panel
    JOINT_COLORS = {
        'head': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'torso': [11, 12, 23, 24],
        'arms': [13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
        'legs': [25, 26, 27, 28, 29, 30, 31, 32],
    }
    COLOR_MAP = {
        'head': (0, 255, 255), 'torso': (0, 0, 255),
        'arms': (255, 0, 0), 'legs': (0, 255, 0),
    }

    def get_joint_color(j):
        for region, joints in JOINT_COLORS.items():
            if j in joints:
                return COLOR_MAP[region]
        return (200, 200, 200)

    class_to_indices = {i: [] for i in range(NUM_CLASSES)}
    for pos, t in enumerate(true_labels):
        class_to_indices[t].append(pos)

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))  # ⬅️ CHANGE THIS (still 5 sample images, can keep)
    fig.suptitle("Skeleton Sample -- Middle Frame per Class",
                 fontsize=14, fontweight='bold')

    for ax, cls in zip(axes, CLASSES):
        label_idx = LABEL_MAP[cls]
        cls_path = os.path.join(DATASET_DIR, 'test', cls)
        videos = get_video_files(cls_path)

        if not videos:
            ax.set_title(f"{cls}\n(no videos)", fontsize=9)
            ax.axis('off')
            continue

        vid_path = os.path.join(cls_path, random.choice(videos))
        kps, _ = extract_video_keypoints(vid_path)
        mid_kps = kps[150]

        cap = cv2.VideoCapture(vid_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames // 2))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = cv2.resize(frame, (640, 480))

        H, W = frame.shape[:2]
        for (s, e) in SKELETON_EDGES:
            x1, y1 = int(mid_kps[s, 0] * W), int(mid_kps[s, 1] * H)
            x2, y2 = int(mid_kps[e, 0] * W), int(mid_kps[e, 1] * H)
            if not (mid_kps[s, 0] == 0 and mid_kps[s, 1] == 0):
                cv2.line(frame, (x1, y1), (x2, y2), (180, 180, 180), 2)

        for j in range(NUM_JOINTS):
            x, y = int(mid_kps[j, 0] * W), int(mid_kps[j, 1] * H)
            if not (mid_kps[j, 0] == 0 and mid_kps[j, 1] == 0):
                cv2.circle(frame, (x, y), 5, get_joint_color(j), -1)

        indices = class_to_indices[label_idx]
        if indices:
            sample_pos = random.choice(indices)
            pred_name = CLASS_NAMES[pred_labels[sample_pos]]
            true_name = CLASS_NAMES[true_labels[sample_pos]]
        else:
            pred_name = "N/A"
            true_name = CLASS_NAMES[label_idx]

        mark = "OK" if true_name == pred_name else "X"
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"True: {true_name}\nPred: {pred_name} {mark}",
                     fontsize=9, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'skeleton_panel.png'), dpi=150)
    plt.close()

    # 4. Final Report
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_labels = np.load(os.path.join(OUTPUT_DIR, 'train_labels.npy'))
    test_labels_arr = np.load(os.path.join(OUTPUT_DIR, 'test_labels.npy'))

    print("============================================")
    print("  ST-GCN Violence Detection -- Final Report")
    print("============================================")
    print(f"  Model              : ST-GCN")
    print(f"  Partition Strategy : Spatial Configuration")
    print(f"  Joints             : 33 (MediaPipe Pose)")
    print(f"  Temporal Length    : 300 frames (30s @ 10fps)")
    print(f"  Classes (7)        : {', '.join(CLASSES)}")  # ⬅️ CHANGE THIS (5 -> 7)
    print(f"  Train Samples      : {len(train_labels)}")
    print(f"  Test Samples       : {len(test_labels_arr)}")
    print(f"  Total Parameters   : {total_params:,}")
    print("--------------------------------------------")
    print(f"  Final Test Accuracy: {overall_acc:.2f}%")
    print("============================================")
    print(f"\n  All outputs saved to: {OUTPUT_DIR}")