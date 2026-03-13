from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def complete_graph_adj(n: int = 4, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    a = torch.ones((n, n), device=device, dtype=dtype)
    a.fill_diagonal_(0.0)
    return a


def laplacian_from_adj(adj: torch.Tensor, norm_type: str = "symmetric") -> torch.Tensor:
    """
    计算拉普拉斯矩阵（支持规范化）
    
    Args:
        adj: 邻接矩阵 (N, N)
        norm_type: 规范化类型，"symmetric"（对称规范化）、"rw"（随机游走）或 "none"（原始拉普拉斯）
    
    Returns:
        L: 拉普拉斯矩阵 (N, N)
    """
    deg = adj.sum(dim=-1)  # 度向量 (N,)
    
    if norm_type == "none":
        # 原始拉普拉斯: L = D - A
        return torch.diag(deg) - adj
    
    # 规范化拉普拉斯
    if norm_type == "symmetric":
        # 对称规范化: L_sym = I - D^(-1/2) A D^(-1/2)
        # 避免除零
        deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
        deg_inv_sqrt = torch.where(torch.isinf(deg_inv_sqrt), torch.zeros_like(deg_inv_sqrt), deg_inv_sqrt)
        D_inv_sqrt = torch.diag(deg_inv_sqrt)
        L = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype) - D_inv_sqrt @ adj @ D_inv_sqrt
    elif norm_type == "rw":
        # 随机游走规范化: L_rw = I - D^(-1) A
        deg_inv = torch.pow(deg + 1e-8, -1.0)
        deg_inv = torch.where(torch.isinf(deg_inv), torch.zeros_like(deg_inv), deg_inv)
        D_inv = torch.diag(deg_inv)
        L = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype) - D_inv @ adj
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}, must be 'symmetric', 'rw', or 'none'")
    
    return L


@lru_cache(maxsize=8)
def _cached_eigh(key: Tuple[int, str, str]) -> Tuple[torch.Tensor, torch.Tensor]:
    # cache placeholder; real caching is handled by BandSpectralConv storing buffers
    raise RuntimeError("This function should not be called directly.")


class BandSpectralConv(nn.Module):
    """
    Exact spectral conv for a fixed graph:
      X' = U diag(theta) U^T X
    where U from Laplacian eigendecomposition.
    """

    def __init__(self, n_nodes: int = 4, laplacian_norm_type: str = "symmetric"):
        super().__init__()
        self.n_nodes = n_nodes
        self.laplacian_norm_type = laplacian_norm_type
        self.theta = nn.Parameter(torch.ones(n_nodes))

        # will be initialized on first forward (device-aware)
        self.register_buffer("_U", torch.empty(0), persistent=False)

    def _ensure_U(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._U.numel() == 0 or self._U.device != device or self._U.dtype != dtype:
            adj = complete_graph_adj(self.n_nodes, device=device, dtype=dtype)
            lap = laplacian_from_adj(adj, norm_type=self.laplacian_norm_type)
            # lap is symmetric PSD
            _, U = torch.linalg.eigh(lap)
            self._U = U
        return self._U

    def forward(self, x: torch.Tensor, U: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, N, F)
        U: (B, N, N) 或 (N, N) 或 None - 预计算的特征向量矩阵
        return: (B, N, F)
        """
        B, N, Fdim = x.shape
        if N != self.n_nodes:
            raise ValueError(f"Expected N={self.n_nodes}, got {N}")
        
        if U is not None:
            # 使用预计算的U矩阵
            if U.ndim == 2:
                U = U.unsqueeze(0).expand(B, -1, -1)  # (1, N, N) -> (B, N, N)
            elif U.ndim == 3:
                if U.shape[0] != B:
                    raise ValueError(f"U batch size mismatch: {U.shape[0]} vs {B}")
            else:
                raise ValueError(f"U must be 2D or 3D, got {U.ndim}D")
        else:
            # 回退到固定图（向后兼容）
            U_fixed = self._ensure_U(x.device, x.dtype)  # (N, N)
            U = U_fixed.unsqueeze(0).expand(B, -1, -1)  # (1, N, N) -> (B, N, N)
        
        theta = self.theta.to(dtype=x.dtype, device=x.device)  # (N,)
        
        # 对每个样本计算: U[b] @ diag(theta) @ U[b]^T
        # 使用batch矩阵乘法
        theta_diag = torch.diag_embed(theta.unsqueeze(0).expand(B, -1))  # (B, N, N)
        filt = torch.bmm(U, torch.bmm(theta_diag, U.transpose(-2, -1)))  # (B, N, N)
        
        return torch.bmm(filt, x)  # (B, N, F)


class BandGCN(nn.Module):
    def __init__(
        self,
        use_high_dim: bool,
        gcn_out_dim: int,
        dropout_rate: float,
        n_nodes: int = 4,
        laplacian_norm_type: str = "symmetric",
        use_simple_node_dim: bool = False,
        simple_node_dim_mode: str = "keep_mlp_same_dim",
    ):
        super().__init__()
        self.use_high_dim = use_high_dim
        self.use_simple_node_dim = use_simple_node_dim
        self.simple_node_dim_mode = simple_node_dim_mode

        # 根据模式决定 MLP 和线性层的维度
        if use_simple_node_dim and simple_node_dim_mode == "keep_mlp_same_dim":
            # 改进1-主方案：保留 MLP，但保持节点特征维度不变（始终为 1）
            # MLP 层：1 → 1（允许数值变换，但维度不变）
            self.mlp1 = nn.Linear(1, 1)
            self.mlp2 = nn.Linear(1, 1)
            self.drop1 = nn.Dropout(dropout_rate)
            
            self.spec1 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_after_spec1 = nn.Linear(1, 1)  # 保持 1 维
            self.spec2 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_out = nn.Linear(1, 1)  # 保持 1 维
        elif use_simple_node_dim and simple_node_dim_mode == "remove_mlp_scalar_gcn":
            # 改进1-选项A：删除 MLP，仅在标量空间做谱卷积
            # 仅在 use_high_dim=False（标量输出）下才允许
            if use_high_dim:
                raise ValueError("simple_node_dim_mode='remove_mlp_scalar_gcn' 仅在 use_high_dim=False 时可用")
            # MLP 层不会被使用，但为了兼容 forward 逻辑仍创建（不会被调用）
            self.mlp1 = nn.Linear(1, 1)
            self.mlp2 = nn.Linear(1, 1)
            self.drop1 = nn.Dropout(dropout_rate)
            
            self.spec1 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_after_spec1 = nn.Linear(1, 1)  # 保持 1 维
            self.spec2 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_out = nn.Linear(1, 1)  # 保持 1 维
        else:
            # 默认行为：与原实现一致（升维模式）
            self.mlp1 = nn.Linear(1, 4)
            self.mlp2 = nn.Linear(4, 8)
            self.drop1 = nn.Dropout(dropout_rate)
            
            self.spec1 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_after_spec1 = nn.Linear(8, 16)
            self.spec2 = BandSpectralConv(n_nodes=n_nodes, laplacian_norm_type=laplacian_norm_type)
            self.lin_out = nn.Linear(16, gcn_out_dim) if gcn_out_dim != 16 else nn.Identity()
        
        self.drop2 = nn.Dropout(dropout_rate)

    def forward(self, x_node: torch.Tensor, U: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_node: (B,4,1)
        U: (B,4,4) 或 None - 预计算的特征向量矩阵
        returns:
          - if use_high_dim and not use_simple_node_dim: (B,4,d)
          - else: (B,4,1)
        """
        # 改进1：根据 simple_node_dim_mode 决定是否使用 MLP 以及最终特征维度
        if self.use_simple_node_dim and self.simple_node_dim_mode == "remove_mlp_scalar_gcn":
            # 选项A：删除两层 MLP，仅在标量空间做谱卷积；保持输入输出通道数为 1
            # 这里我们直接在 1 维通道上做两次谱卷积
            x = x_node  # (B,4,1)
            x = F.elu(self.spec1(x, U=U))  # (B,4,1)
            x = F.elu(self.spec2(x, U=U))  # (B,4,1)
        elif self.use_simple_node_dim and self.simple_node_dim_mode == "keep_mlp_same_dim":
            # 改进1-主方案：保留 MLP，但保持节点特征维度不变（始终为 1）
            # 所有层都是 1 → 1 的映射，允许数值变换但维度不变
            x = F.relu(self.mlp1(x_node))  # (B,4,1)
            x = F.relu(self.mlp2(x))  # (B,4,1)
            x = self.drop1(x)

            x = F.elu(self.lin_after_spec1(self.spec1(x, U=U)))  # (B,4,1)
            x = F.elu(self.lin_out(self.spec2(x, U=U)))  # (B,4,1)
        else:
            # 默认行为：与原实现一致（升维模式）
            x = F.relu(self.mlp1(x_node))  # (B,4,4)
            x = F.relu(self.mlp2(x))  # (B,4,8)
            x = self.drop1(x)

            x = F.elu(self.lin_after_spec1(self.spec1(x, U=U)))  # (B,4,16)
            x = F.elu(self.lin_out(self.spec2(x, U=U)))  # (B,4,gcn_out_dim)

        x = self.drop2(x)

        # 在 simple_node_dim 模式下，始终返回 1 维（忽略 use_high_dim 设置）
        if self.use_simple_node_dim:
            # keep_mlp_same_dim 和 remove_mlp_scalar_gcn 都保持维度为 1
            return x  # 已经是 (B,4,1)
        
        # 默认行为：根据 use_high_dim 决定输出维度
        if self.use_high_dim:
            return x  # (B,4,gcn_out_dim)
        # readout: average over feature dimension to scalar per node
        return x.mean(dim=-1, keepdim=True)  # (B,4,1)


class MultiBandGCN(nn.Module):
    def __init__(
        self,
        n_bands: int,
        use_high_dim: bool,
        gcn_out_dim: int,
        dropout_rate: float,
        laplacian_norm_type: str = "symmetric",
        use_simple_node_dim: bool = False,
        simple_node_dim_mode: str = "keep_mlp_same_dim",
    ):
        super().__init__()
        self.n_bands = n_bands
        self.branches = nn.ModuleList(
            [
                BandGCN(
                    use_high_dim=use_high_dim,
                    gcn_out_dim=gcn_out_dim,
                    dropout_rate=dropout_rate,
                    laplacian_norm_type=laplacian_norm_type,
                    use_simple_node_dim=use_simple_node_dim,
                    simple_node_dim_mode=simple_node_dim_mode,
                )
                for _ in range(n_bands)
            ]
        )

    def forward(self, x_node: torch.Tensor, U_eigenvec: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_node: (B,5,4,1)
        U_eigenvec: (B,5,4,4) 或 None - 每个频段的特征向量矩阵
        returns: (B,5,4,d_node)
        """
        if x_node.ndim != 4:
            raise ValueError(f"x_node must be (B,5,4,1), got {tuple(x_node.shape)}")
        B, bands, N, _ = x_node.shape
        if bands != self.n_bands:
            raise ValueError(f"Expected bands={self.n_bands}, got {bands}")
        
        if U_eigenvec is not None:
            if U_eigenvec.shape != (B, self.n_bands, 4, 4):
                raise ValueError(f"U_eigenvec shape mismatch: expected {(B, self.n_bands, 4, 4)}, got {U_eigenvec.shape}")
        
        outs = []
        for b in range(self.n_bands):
            U_band = U_eigenvec[:, b, :, :] if U_eigenvec is not None else None  # (B, 4, 4)
            outs.append(self.branches[b](x_node[:, b, :, :], U=U_band))
        return torch.stack(outs, dim=1)

