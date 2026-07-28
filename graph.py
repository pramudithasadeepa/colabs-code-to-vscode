"""
ST-GCN Graph Definition — Spatial Configuration Partitioning.

Builds the (3, 33, 33) adjacency matrices used by the ST-GCN model:
  subset 0 : self-loops
  subset 1 : centripetal  (neighbour closer to gravity centre)
  subset 2 : centrifugal  (neighbour farther from gravity centre)
"""

from collections import deque
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")            # non-interactive backend for saving figures
import matplotlib.pyplot as plt

from config import NUM_JOINTS, OUTPUT_DIR, ADJACENCY_PATH

V = NUM_JOINTS  # 33

MEDIAPIPE_JOINTS = {
    0: 'nose', 1: 'left_eye_inner', 2: 'left_eye', 3: 'left_eye_outer',
    4: 'right_eye_inner', 5: 'right_eye', 6: 'right_eye_outer',
    7: 'left_ear', 8: 'right_ear', 9: 'mouth_left', 10: 'mouth_right',
    11: 'left_shoulder', 12: 'right_shoulder', 13: 'left_elbow',
    14: 'right_elbow', 15: 'left_wrist', 16: 'right_wrist',
    17: 'left_pinky', 18: 'right_pinky', 19: 'left_index',
    20: 'right_index', 21: 'left_thumb', 22: 'right_thumb',
    23: 'left_hip', 24: 'right_hip', 25: 'left_knee', 26: 'right_knee',
    27: 'left_ankle', 28: 'right_ankle', 29: 'left_heel',
    30: 'right_heel', 31: 'left_foot_index', 32: 'right_foot_index',
}

SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def build_adjacency_matrix() -> np.ndarray:
    """Build (3, V, V) adjacency with spatial configuration partitioning."""
    # Raw adjacency
    A_raw = np.zeros((V, V), dtype=np.float32)
    for (i, j) in SKELETON_EDGES:
        A_raw[i, j] = 1.0
        A_raw[j, i] = 1.0

    # BFS distance from gravity centre (hip joint 23)
    center = 23
    dist = [-1] * V
    dist[center] = 0
    q = deque([center])
    while q:
        node = q.popleft()
        for nb in range(V):
            if A_raw[node, nb] > 0 and dist[nb] == -1:
                dist[nb] = dist[node] + 1
                q.append(nb)
    dist = [d if d >= 0 else 999 for d in dist]

    # Three subsets
    A = np.zeros((3, V, V), dtype=np.float32)
    for i in range(V):
        A[0, i, i] = 1.0  # self-loop

    for (i, j) in SKELETON_EDGES:
        if dist[j] < dist[i]:
            A[1, i, j] = 1.0
        elif dist[j] > dist[i]:
            A[2, i, j] = 1.0
        else:
            A[1, i, j] = 1.0
            A[2, j, i] = 1.0

    # Symmetric normalisation  D^{-1/2} A D^{-1/2}
    for k in range(3):
        D = np.sum(A[k], axis=1)
        D_inv_sqrt = np.where(D > 0, 1.0 / np.sqrt(D), 0.0)
        D_mat = np.diag(D_inv_sqrt)
        A[k] = D_mat @ A[k] @ D_mat

    return A


def save_adjacency(A: np.ndarray) -> None:
    """Save adjacency matrix and heatmap visualisation."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(ADJACENCY_PATH, A)
    print(f"Adjacency matrix saved -- shape: {A.shape}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    titles = ['Self (Subset 0)', 'Centripetal (Subset 1)', 'Centrifugal (Subset 2)']
    for k, (ax, title) in enumerate(zip(axes, titles)):
        im = ax.imshow(A[k], cmap='viridis', aspect='auto')
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Joint Index')
        ax.set_ylabel('Joint Index')
        plt.colorbar(im, ax=ax)
    plt.suptitle("Spatial Configuration Partitioning -- Adjacency Matrices",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'adjacency_heatmaps.png'), dpi=150)
    plt.close()
    print("Adjacency heatmap saved.")
