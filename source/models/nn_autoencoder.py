from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Parent complete graph edges (4 nodes): fixed ordering
PARENT_EDGES: List[Tuple[int, int]] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
EDGE_TO_INDEX: Dict[Tuple[int, int], int] = {e: i for i, e in enumerate(PARENT_EDGES)}


def edge_index(u: int, v: int) -> int:
    if u > v:
        u, v = v, u
    return EDGE_TO_INDEX[(u, v)]


@dataclass(frozen=True)
class SubgraphSpec:
    nodes: Tuple[int, int, int]  # parent node ids
    edges: Tuple[int, int, int]  # parent edge indices (len=3)


SUBGRAPHS: Tuple[SubgraphSpec, ...] = (
    # exclude 0 -> (1,2,3)
    SubgraphSpec(nodes=(1, 2, 3), edges=(edge_index(1, 2), edge_index(1, 3), edge_index(2, 3))),
    # exclude 1 -> (0,2,3)
    SubgraphSpec(nodes=(0, 2, 3), edges=(edge_index(0, 2), edge_index(0, 3), edge_index(2, 3))),
    # exclude 2 -> (0,1,3)
    SubgraphSpec(nodes=(0, 1, 3), edges=(edge_index(0, 1), edge_index(0, 3), edge_index(1, 3))),
    # exclude 3 -> (0,1,2)
    SubgraphSpec(nodes=(0, 1, 2), edges=(edge_index(0, 1), edge_index(0, 2), edge_index(1, 2))),
)


def clamp_nonneg_(module: nn.Module) -> None:
    for p in module.parameters():
        if p.requires_grad:
            p.data.clamp_(min=0.0)


class NonNegEncoder(nn.Module):
    """
    输入:
      H_parent: (B,5,4,d_node)
      E_parent: (B,5,6,1)
    输出:
      node_s: (B,4,3)  (4个子图, 每个3个节点标量)
      edge_s: (B,4,3)  (4个子图, 每个3条边标量)
    """

    def __init__(self, d_node: int, n_bands: int = 5, enforce_nonneg: str = "softplus"):
        super().__init__()
        self.d_node = d_node
        self.n_bands = n_bands
        self.enforce_nonneg = enforce_nonneg

        # weights (initialized per doc defaults)
        self.w_self = nn.Parameter(torch.full((4, 3, n_bands, d_node), 0.2))
        self.alpha_cross = nn.Parameter(torch.full((4, 3, 3, n_bands), 1.0))
        self.b_node = nn.Parameter(torch.zeros((4, 3)))
        self.w_edge = nn.Parameter(torch.full((4, 3, n_bands), 0.2))
        self.b_edge = nn.Parameter(torch.zeros((4, 3)))

    def _nonneg(self, x: torch.Tensor) -> torch.Tensor:
        if self.enforce_nonneg == "softplus":
            return F.softplus(x)
        return torch.clamp(x, min=0.0)

    def forward(self, H_parent: torch.Tensor, E_parent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, bands, n_nodes, d = H_parent.shape
        if bands != self.n_bands or n_nodes != 4 or d != self.d_node:
            raise ValueError(f"Bad H_parent shape: {tuple(H_parent.shape)}")
        if E_parent.shape != (B, self.n_bands, 6, 1):
            raise ValueError(f"Bad E_parent shape: {tuple(E_parent.shape)}")

        # scalar view of node features per band (B,5,4)
        H_scalar = H_parent.mean(dim=-1)  # (B,5,4)
        E_scalar = E_parent.squeeze(-1)  # (B,5,6)

        node_out = torch.zeros((B, 4, 3), device=H_parent.device, dtype=H_parent.dtype)
        edge_out = torch.zeros((B, 4, 3), device=H_parent.device, dtype=H_parent.dtype)

        for g, spec in enumerate(SUBGRAPHS):
            # g 是子图索引，同时也是被排除的父节点ID（缺失节点）
            missing_node = g  # 当前子图缺失的父节点
            
            # nodes
            for i, pnode in enumerate(spec.nodes):
                # self contribution: sum over bands, then average over d via elementwise weight
                # H_parent: (B,5,d), w_self: (5,d)
                h = H_parent[:, :, pnode, :]  # (B,5,d)
                w = self.w_self[g, i, :, :]  # (5,d)
                s_self = (h * w.unsqueeze(0)).sum(dim=-1).mean(dim=-1)  # (B,)

                # cross contribution: 3 edges (triangle) each contributes
                s_cross = torch.zeros((B,), device=H_parent.device, dtype=H_parent.dtype)
                for j, pedge in enumerate(spec.edges):
                    u, v = PARENT_EDGES[pedge]
                    
                    if pnode == u:
                        # 当前节点是边的端点u，邻节点是v
                        neigh = v
                        coh = E_scalar[:, :, pedge]  # 使用当前边的COH
                    elif pnode == v:
                        # 当前节点是边的端点v，邻节点是u
                        neigh = u
                        coh = E_scalar[:, :, pedge]  # 使用当前边的COH
                    else:
                        # 当前节点不在当前边的端点上
                        # 使用缺失节点作为邻节点，并找到pnode与缺失节点之间的边
                        neigh = missing_node  # 缺失节点 = g
                        edge_idx = edge_index(pnode, missing_node)  # 找到pnode与缺失节点之间的边索引
                        coh = E_scalar[:, :, edge_idx]  # 使用该边的COH
                    
                    # 获取邻节点的标量特征
                    h_nei = H_scalar[:, :, neigh]  # (B,5)
                    
                    # 计算交叉连接贡献
                    a = self.alpha_cross[g, i, j, :]  # (5,)
                    s_cross = s_cross + (h_nei * coh * a.unsqueeze(0)).sum(dim=-1)  # sum over bands -> (B,)

                node_out[:, g, i] = s_self + s_cross + self.b_node[g, i]

            # edges
            for k, pedge in enumerate(spec.edges):
                coh = E_scalar[:, :, pedge]  # (B,5)
                w = self.w_edge[g, k, :]  # (5,)
                edge_out[:, g, k] = (coh * w.unsqueeze(0)).sum(dim=-1) + self.b_edge[g, k]

        # enforce nonneg outputs (keeps recon-loss well-defined)
        node_out = self._nonneg(node_out)
        edge_out = self._nonneg(edge_out)
        return node_out, edge_out


class NonNegDecoder(nn.Module):
    """
    输入:
      node_s: (B,4,3)
      edge_s: (B,4,3)
    输出:
      H_hat: (B,5,4,1)
      E_hat: (B,5,6,1)
    """

    def __init__(self, n_bands: int = 5, enforce_nonneg: str = "softplus"):
        super().__init__()
        self.n_bands = n_bands
        self.enforce_nonneg = enforce_nonneg

        # weights
        self.w_recon_node = nn.Parameter(torch.full((4, 3, n_bands), 0.2))
        self.b_recon_node = nn.Parameter(torch.zeros((4, n_bands)))
        self.w_recon_edge = nn.Parameter(torch.full((6, 2, n_bands), 0.2))
        self.b_recon_edge = nn.Parameter(torch.zeros((6, n_bands)))

        # precompute containment maps
        self.node_contains: List[List[Tuple[int, int]]] = [[] for _ in range(4)]  # parent node -> list[(g,local_i)]
        self.edge_contains: List[List[Tuple[int, int]]] = [[] for _ in range(6)]  # parent edge -> list[(g,local_k)]
        for g, spec in enumerate(SUBGRAPHS):
            for li, pnode in enumerate(spec.nodes):
                self.node_contains[pnode].append((g, li))
            for lk, pedge in enumerate(spec.edges):
                self.edge_contains[pedge].append((g, lk))
        # sanity: node in 3 subgraphs, edge in 2 subgraphs
        assert all(len(v) == 3 for v in self.node_contains)
        assert all(len(v) == 2 for v in self.edge_contains)

    def _nonneg(self, x: torch.Tensor) -> torch.Tensor:
        if self.enforce_nonneg == "softplus":
            return F.softplus(x)
        return torch.clamp(x, min=0.0)

    def forward(self, node_s: torch.Tensor, edge_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if node_s.ndim != 3 or node_s.shape[1:] != (4, 3):
            raise ValueError(f"node_s must be (B,4,3), got {tuple(node_s.shape)}")
        if edge_s.ndim != 3 or edge_s.shape[1:] != (4, 3):
            raise ValueError(f"edge_s must be (B,4,3), got {tuple(edge_s.shape)}")

        B = node_s.shape[0]
        H_hat = torch.zeros((B, self.n_bands, 4), device=node_s.device, dtype=node_s.dtype)
        E_hat = torch.zeros((B, self.n_bands, 6), device=node_s.device, dtype=node_s.dtype)

        # nodes
        for pnode in range(4):
            contain = self.node_contains[pnode]  # len=3
            for f in range(self.n_bands):
                s = 0.0
                for k, (g, li) in enumerate(contain):
                    w = self.w_recon_node[pnode, k, f]
                    s = s + w * node_s[:, g, li]
                H_hat[:, f, pnode] = s + self.b_recon_node[pnode, f]

        # edges
        for pedge in range(6):
            contain = self.edge_contains[pedge]  # len=2
            for f in range(self.n_bands):
                s = 0.0
                for k, (g, lk) in enumerate(contain):
                    w = self.w_recon_edge[pedge, k, f]
                    s = s + w * edge_s[:, g, lk]
                E_hat[:, f, pedge] = s + self.b_recon_edge[pedge, f]

        H_hat = self._nonneg(H_hat).unsqueeze(-1)  # (B,5,4,1)
        E_hat = self._nonneg(E_hat).unsqueeze(-1)  # (B,5,6,1)
        return H_hat, E_hat

    @torch.no_grad()
    def linear_map_for_subgraph(self, subgraph_idx: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        返回 W_soc: (D,6), D = 5*4 + 5*6 = 50
        定义为: flatten(decoder(one_hot_basis) - decoder(zeros))，从而消除bias影响。
        """
        if not (0 <= subgraph_idx < 4):
            raise ValueError("subgraph_idx must be 0..3")
        if device is None:
            device = next(self.parameters()).device
        base_node = torch.zeros((1, 4, 3), device=device, dtype=dtype)
        base_edge = torch.zeros((1, 4, 3), device=device, dtype=dtype)
        H0, E0 = self.forward(base_node, base_edge)
        y0 = torch.cat([H0.flatten(1), E0.flatten(1)], dim=1)  # (1,50)

        W = []
        for j in range(6):
            node = base_node.clone()
            edge = base_edge.clone()
            if j < 3:
                node[:, subgraph_idx, j] = 1.0
            else:
                edge[:, subgraph_idx, j - 3] = 1.0
            Hj, Ej = self.forward(node, edge)
            yj = torch.cat([Hj.flatten(1), Ej.flatten(1)], dim=1)
            W.append((yj - y0).squeeze(0))  # (50,)
        return torch.stack(W, dim=1)  # (50,6)

