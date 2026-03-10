from __future__ import annotations

import torch
import torch.nn as nn


class SubgraphClassifier(nn.Module):
    def __init__(self, in_dim: int = 6, n_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

