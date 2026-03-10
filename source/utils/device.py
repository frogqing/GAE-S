from __future__ import annotations


def resolve_device(device: str) -> str:
    device = (device or "cpu").lower().strip()
    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return device

