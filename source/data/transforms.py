from __future__ import annotations

import torch


def ensure_non_negative(x: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    return torch.clamp(x, min=eps)

