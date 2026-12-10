"""Transformer forecasters for the city grid, trained and evaluated exactly like Graph WaveNet in forecast_seeds.py.

Both models read the TGNN's nine per-cell features over a 12-step (two-hour) history, predict the per-cell-scaled
demand of all three slices for 1..6 steps ahead as a residual over the last value, are trained for 20 epochs x 1,500
random 32x32 patches with the best epoch chosen on validation days 41-44, and are tiled over the city at test time.

  patchtst   PatchTST (Nie et al., ICLR 2023): each cell's window is cut into four patches of three steps; every
             patch is embedded linearly with a learned position embedding and passed through a transformer encoder;
             cells are independent (PatchTST's channel independence), so there is no spatial mixing.
  itrans     iTransformer (Liu et al., ICLR 2024): each cell's whole window is one token and attention runs across
             the 1,024 cells of a patch, so the model learns spatial dependence without a graph.

Both: d = 64, 4 heads, 2 encoder layers, feed-forward 128, dropout 0.1.
Run through forecast_seeds.py:  train patchtst <seed> | eval patchtst <seed>  (likewise itrans).
"""
from __future__ import annotations

import torch
from torch import nn

D_MODEL, HEADS, LAYERS, FF, DROP = 64, 4, 2, 128, 0.1


def _encoder():
    layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, FF, DROP, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)


class PatchTST(nn.Module):
    def __init__(self, f_in=9, window=12, patch=3, hmax=6):
        super().__init__()
        self.np, self.patch, self.hmax = window // patch, patch, hmax
        self.embed = nn.Linear(patch * f_in, D_MODEL)
        self.pos = nn.Parameter(torch.randn(self.np, D_MODEL) * 0.02)
        self.enc = _encoder()
        self.head = nn.Linear(self.np * D_MODEL, hmax * 3)

    def forward(self, x, cells=None, A=None):
        b, n, T, f = x.shape
        last = x[:, :, -1, 0:3]
        z = x.reshape(b * n, self.np, self.patch * f)
        z = self.enc(self.embed(z) + self.pos)
        out = self.head(z.reshape(b * n, -1)).reshape(b, n, self.hmax, 3)
        return torch.relu(last[:, :, None] + out)


class ITransformer(nn.Module):
    def __init__(self, f_in=9, window=12, hmax=6):
        super().__init__()
        self.hmax = hmax
        self.embed = nn.Linear(window * f_in, D_MODEL)
        self.enc = _encoder()
        self.head = nn.Linear(D_MODEL, hmax * 3)

    def forward(self, x, cells=None, A=None):
        b, n, T, f = x.shape
        last = x[:, :, -1, 0:3]
        z = self.enc(self.embed(x.reshape(b, n, T * f)))          # attention across the n cells
        return torch.relu(last[:, :, None] + self.head(z).reshape(b, n, self.hmax, 3))


MODELS = {"patchtst": PatchTST, "itrans": ITransformer}
