"""
ST-GCN Model Architecture (5-class violence detection).
"""

import torch
import torch.nn as nn

from config import NUM_CLASSES, IN_CHANNELS, DROPOUT, NUM_JOINTS


class SpatialGraphConv(nn.Module):
    """Graph convolution across spatial (joint) dimension."""

    def __init__(self, in_channels: int, out_channels: int, num_subsets: int = 3):
        super().__init__()
        self.num_subsets = num_subsets
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(num_subsets)
        ])
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, A):
        # x: (N, C, T, V),  A: (3, V, V)
        out = None
        for k, conv in enumerate(self.convs):
            x_proj = conv(x)                                    # (N, C_out, T, V)
            x_agg = torch.einsum('nctv,vw->nctw', x_proj, A[k])
            out = x_agg if out is None else out + x_agg
        return self.bn(out)


class STGCNBlock(nn.Module):
    """One ST-GCN block: spatial graph conv -> temporal conv -> residual."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 dropout: float = 0.5):
        super().__init__()
        self.sgc = SpatialGraphConv(in_ch, out_ch)
        self.bn_s = nn.BatchNorm2d(out_ch)

        self.tcn = nn.Conv2d(out_ch, out_ch, kernel_size=(9, 1),
                             stride=(stride, 1), padding=(4, 0))
        self.bn_t = nn.BatchNorm2d(out_ch)

        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        self.residual = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x, A):
        res = self.residual(x)
        x = self.relu(self.bn_s(self.sgc(x, A)))
        x = self.drop(self.relu(self.bn_t(self.tcn(x))))
        return x + res


class STGCN(nn.Module):
    """Full ST-GCN classifier."""

    def __init__(self, num_classes: int = NUM_CLASSES,
                 in_channels: int = IN_CHANNELS,
                 dropout: float = DROPOUT):
        super().__init__()
        ch = [64, 64, 64, 128, 128, 128, 256, 256, 256]
        layers = []
        prev = in_channels
        for c in ch:
            layers.append(STGCNBlock(prev, c, dropout=dropout))
            prev = c
        self.layers = nn.ModuleList(layers)
        self.fc = nn.Linear(256, num_classes)
        self.bn_in = nn.BatchNorm1d(in_channels * NUM_JOINTS)  # input norm

        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"STGCN initialised -- Trainable parameters: {total:,}")

    def forward(self, x, A):
        # x: (N, C, T, V)
        for layer in self.layers:
            x = layer(x, A)
        x = x.mean(dim=[2, 3])  # global average pool over T and V  -> (N, 256)
        return self.fc(x)       # (N, num_classes)
