"""
Full-dataset feature extraction  (train & test splits).
Extracts pose keypoints from every video and builds ST-GCN input tensors.
"""

import os
import numpy as np
import torch
from tqdm import tqdm

from config import (
    DATASET_DIR, OUTPUT_DIR, CLASSES, LABEL_MAP, FIXED_FRAMES, NUM_JOINTS
)
from preprocessing import get_video_files
from pose_estimation import ensure_pose_model, extract_video_keypoints, create_landmarker


def build_stgcn_input(keypoints_sequence: np.ndarray) -> torch.Tensor:
    """
    Parameters
    ----------
    keypoints_sequence : (FIXED_FRAMES, 33, 4)  — x, y, z, visibility

    Returns
    -------
    Tensor of shape (1, 3, FIXED_FRAMES, 33)
    """
    xyz = keypoints_sequence[:, :, :3]                        # drop visibility
    mean_joint = xyz.mean(axis=1, keepdims=True)              # translation-invariant
    xyz = xyz - mean_joint
    xyz = xyz.transpose(2, 0, 1)                              # (3, T, V)
    return torch.from_numpy(xyz).float().unsqueeze(0)         # (1, 3, T, V)


def process_split(split_name: str):
    """
    Process one dataset split (train or test).

    Returns
    -------
    stacked : Tensor (N, 3, FIXED_FRAMES, 33)
    labels  : np.ndarray (N,) int64
    """
    split_path = os.path.join(DATASET_DIR, split_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_tensors: list[torch.Tensor] = []
    all_labels: list[int] = []
    skipped: list[dict] = []
    low_pose_count = 0

    print(f"\nProcessing split: {split_name.upper()}")
    print("=" * 55)

    # Download model once and create a single reusable landmarker
    model_path = ensure_pose_model()
    print(f"Pose model ready ({os.path.getsize(model_path) / 1024 / 1024:.1f} MB)")
    landmarker = create_landmarker(model_path)

    try:
        for cls in CLASSES:
            cls_path = os.path.join(split_path, cls)
            label = LABEL_MAP[cls]
            videos = get_video_files(cls_path)
            processed = 0
            skip_count = 0

            for vf in tqdm(videos, desc=f"  {cls}", leave=False):
                vpath = os.path.join(cls_path, vf)
                try:
                    kps, no_pose_ratio = extract_video_keypoints(
                        vpath, landmarker=landmarker
                    )
                    # Always include the video — even with low pose detection
                    # The model will learn from whatever signal is available
                    if no_pose_ratio > 0.8:
                        low_pose_count += 1
                    tensor = build_stgcn_input(kps)
                    all_tensors.append(tensor)
                    all_labels.append(label)
                    processed += 1
                except Exception as e:
                    skipped.append({'path': vpath, 'class': cls, 'reason': str(e)})
                    skip_count += 1

            print(f"  {cls:<12} processed={processed}  skipped={skip_count}")
    finally:
        landmarker.close()

    if not all_tensors:
        raise RuntimeError(
            f"No tensors were produced for split '{split_name}'. "
            f"All {len(skipped)} videos failed with errors. "
            "Check video file integrity and the pose model."
        )

    stacked = torch.cat(all_tensors, dim=0)
    labels = np.array(all_labels, dtype=np.int64)

    torch.save(stacked, os.path.join(OUTPUT_DIR, f'{split_name}_tensors.pt'))
    np.save(os.path.join(OUTPUT_DIR, f'{split_name}_labels.npy'), labels)

    print(f"\n  {split_name} -- Total saved: {stacked.shape[0]} tensors")
    print(f"   Tensor shape : {stacked.shape}")
    print(f"   Labels shape : {labels.shape}")
    if low_pose_count > 0:
        print(f"   Low-pose videos (>80% empty): {low_pose_count}")

    if skipped:
        print(f"\n   Skipped {len(skipped)} videos (errors):")
        for s in skipped[:10]:
            print(f"    {s['class']} | {os.path.basename(s['path'])} | {s['reason']}")
        if len(skipped) > 10:
            print(f"    ... and {len(skipped) - 10} more")

    return stacked, labels
