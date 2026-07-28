"""
Model Training (configurable epochs, default 50).
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import StepLR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    OUTPUT_DIR, ADJACENCY_PATH, SEED,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    LR_STEP_SIZE, LR_GAMMA, NUM_CLASSES,
)
from model import STGCN


def train_model():
    """Run the full training loop and save the best model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_X = torch.load(os.path.join(OUTPUT_DIR, 'train_tensors.pt'),
                         weights_only=True)
    train_y = torch.tensor(
        np.load(os.path.join(OUTPUT_DIR, 'train_labels.npy')),
        dtype=torch.long,
    )

    dataset = TensorDataset(train_X, train_y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        worker_init_fn=lambda _: np.random.seed(SEED))

    A_tensor = torch.from_numpy(np.load(ADJACENCY_PATH)).float().to(device)
    model = STGCN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)

    best_acc = 0.0
    loss_hist, acc_hist = [], []

    print(f"\nTraining on {device}")
    print("=" * 55)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch, A_tensor)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

        scheduler.step()
        avg_loss = total_loss / total
        acc = correct / total * 100
        loss_hist.append(avg_loss)
        acc_hist.append(acc)

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(),
                       os.path.join(OUTPUT_DIR, 'best_stgcn_model.pth'))

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>3}/{EPOCHS}  Loss: {avg_loss:.4f}  "
                  f"Acc: {acc:.1f}%  (Best: {best_acc:.1f}%)")

    # Save training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(loss_hist, 'b-o', markersize=3)
    ax1.set_title('Training Loss'); ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss'); ax1.grid(True)
    ax2.plot(acc_hist, 'g-o', markersize=3)
    ax2.set_title('Training Accuracy'); ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)'); ax2.grid(True)
    plt.suptitle("ST-GCN Training Curves", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()

    print(f"\nTraining Complete -- Best Accuracy: {best_acc:.1f}%")
    return model, best_acc
