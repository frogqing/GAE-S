from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch


class CheckpointManager:
    def __init__(self, checkpoints_dir: Union[str, Path]):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.best_auc: float = float("-inf")
        self.best_loss: float = float("inf")

    def _save(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def save_last(
        self,
        model,
        optimizer,
        epoch: int,
        global_step: int,
        cfg_dict: Dict[str, Any],
        social_subgraph_idx: Optional[int],
    ) -> Path:
        path = self.checkpoints_dir / "last.ckpt"
        self._save(
            path,
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                "epoch": epoch,
                "global_step": global_step,
                "config": cfg_dict,
                "social_subgraph_idx": social_subgraph_idx,
            },
        )
        return path

    def maybe_save_best_auc(
        self,
        val_auc: float,
        model,
        optimizer,
        epoch: int,
        global_step: int,
        cfg_dict: Dict[str, Any],
        social_subgraph_idx: Optional[int],
    ) -> Optional[Path]:
        if val_auc > self.best_auc:
            self.best_auc = float(val_auc)
            path = self.checkpoints_dir / "best_auc.ckpt"
            self._save(
                path,
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_auc": float(val_auc),
                    "config": cfg_dict,
                    "social_subgraph_idx": social_subgraph_idx,
                },
            )
            return path
        return None

    def maybe_save_best_loss(
        self,
        val_loss: float,
        model,
        optimizer,
        epoch: int,
        global_step: int,
        cfg_dict: Dict[str, Any],
        social_subgraph_idx: Optional[int],
    ) -> Optional[Path]:
        if val_loss < self.best_loss:
            self.best_loss = float(val_loss)
            path = self.checkpoints_dir / "best_loss.ckpt"
            self._save(
                path,
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_loss": float(val_loss),
                    "config": cfg_dict,
                    "social_subgraph_idx": social_subgraph_idx,
                },
            )
            return path
        return None

