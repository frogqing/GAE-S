from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.graph_utils import coh_to_adjacency, compute_laplacian_eigenvec


@dataclass(frozen=True)
class Sample:
    x_node: torch.Tensor  # (5,4,1)
    e_edge: torch.Tensor  # (5,6,1)
    U_eigenvec: torch.Tensor  # (5,4,4) - 预计算的特征向量矩阵
    y: Optional[torch.Tensor]  # ()


class GAESDataset(Dataset):
    """
    约定的数据格式（建议）：
    - NPZ 文件包含：
      - x_node: (N,5,4,1) float32/float64
      - e_edge: (N,5,6,1) float32/float64
      - y:      (N,) int64 (可选：预训练时可不提供)
    """

    def __init__(self, npz_path: Union[str, Path], supervised: bool = True, laplacian_norm_type: str = "symmetric"):
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.npz_path}")
        data = np.load(self.npz_path, allow_pickle=False)
        self.x_node = data["x_node"]
        self.e_edge = data["e_edge"]
        self.y = data["y"] if ("y" in data.files) else None
        self.supervised = supervised
        self.laplacian_norm_type = laplacian_norm_type
        
        if supervised and self.y is None:
            raise ValueError("Supervised dataset requires `y` in NPZ.")

        if self.x_node.ndim != 4 or self.x_node.shape[1:] != (5, 4, 1):
            raise ValueError(f"x_node shape must be (N,5,4,1), got {self.x_node.shape}")
        if self.e_edge.ndim != 4 or self.e_edge.shape[1:] != (5, 6, 1):
            raise ValueError(f"e_edge shape must be (N,5,6,1), got {self.e_edge.shape}")
        
        # 预处理：计算每个样本、每个频段的拉普拉斯矩阵特征值分解
        print(f"Preprocessing: computing Laplacian eigendecomposition for {self.x_node.shape[0]} samples...")
        # 将COH转换为加权邻接矩阵
        adj = coh_to_adjacency(self.e_edge)  # (N, 5, 4, 4)
        # 计算特征值分解
        self.U_eigenvec = compute_laplacian_eigenvec(adj, norm_type=laplacian_norm_type)  # (N, 5, 4, 4)
        print(f"Preprocessing complete: U_eigenvec shape {self.U_eigenvec.shape}")

    def __len__(self) -> int:
        return int(self.x_node.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x_node = torch.from_numpy(self.x_node[idx]).float()
        e_edge = torch.from_numpy(self.e_edge[idx]).float()
        U_eigenvec = torch.from_numpy(self.U_eigenvec[idx]).float()
        out: Dict[str, torch.Tensor] = {
            "x_node": x_node,
            "e_edge": e_edge,
            "U_eigenvec": U_eigenvec,
        }
        if self.y is not None:
            out["y"] = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return out

