from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_recon_loss(recon_loss: str) -> nn.Module:
    recon_loss = recon_loss.upper().strip()
    if recon_loss == "MSE":
        return nn.MSELoss()
    if recon_loss == "IS":
        # provided by beta-divergence-metrics package
        from torchbd.loss import BetaDivLoss  # type: ignore

        return BetaDivLoss(beta=0, reduction="mean")
    raise ValueError(f"Unknown recon_loss: {recon_loss}")


def compute_recon_loss(
    loss_fn: nn.Module,
    x_node: torch.Tensor,
    e_edge: torch.Tensor,
    H_hat: torch.Tensor,
    E_hat: torch.Tensor,
) -> torch.Tensor:
    # flatten all but batch; keep non-neg values expected by beta divergence
    pred = torch.cat([H_hat.flatten(1), E_hat.flatten(1)], dim=1)
    tgt = torch.cat([x_node.flatten(1), e_edge.flatten(1)], dim=1)
    return loss_fn(pred, tgt)


def compute_residual_loss(
    decoder,
    subgraph_feat: torch.Tensor,
    social_idx: int,
    target_vec: torch.Tensor,
) -> torch.Tensor:
    """
    residual loss:
      - recon_other = decoder(other_subgraphs)  (bias included)
      - R = target - recon_other
      - s_opt = argmin ||W_soc s - R||^2
      - loss = mse(s_soc, s_opt)

    Inputs:
      decoder: NonNegDecoder
      subgraph_feat: (B,4,6) [node3|edge3]
      social_idx: int
      target_vec: (B,50) flattened [x_node(5*4) + e_edge(5*6)]
    """
    if subgraph_feat.ndim != 3 or subgraph_feat.shape[1:] != (4, 6):
        raise ValueError(f"subgraph_feat must be (B,4,6), got {tuple(subgraph_feat.shape)}")
    B = subgraph_feat.shape[0]
    node_s = subgraph_feat[:, :, :3]
    edge_s = subgraph_feat[:, :, 3:]

    # zero-out social subgraph to build recon_other
    node_other = node_s.clone()
    edge_other = edge_s.clone()
    node_other[:, social_idx, :] = 0.0
    edge_other[:, social_idx, :] = 0.0
    H_other, E_other = decoder(node_other, edge_other)
    recon_other = torch.cat([H_other.flatten(1), E_other.flatten(1)], dim=1)  # (B,50)

    R = target_vec - recon_other  # (B,50)

    # W_soc: (50,6), device-aware
    W_soc = decoder.linear_map_for_subgraph(social_idx, device=R.device, dtype=R.dtype)  # (50,6)
    # solve least squares for each sample
    # torch.linalg.lstsq expects A:(m,n), B:(m,k) -> X:(n,k)
    # here k=B, so transpose
    # old : sol = torch.linalg.lstsq(W_soc, R.T).solution  # (6,B)

    # 使用伪逆求最小二乘解，支持反向传播
    # sol: (6, B)
    sol = torch.linalg.pinv(W_soc) @ R.T
    s_opt = sol.T  # (B,6)

    s_soc = subgraph_feat[:, social_idx, :]  # (B,6)
    return F.mse_loss(s_soc, s_opt)


def compute_total_loss(
    class_loss: torch.Tensor,
    recon_loss: torch.Tensor,
    residual_loss: torch.Tensor,
    alpha: float,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    return alpha * class_loss + beta * recon_loss + gamma * residual_loss

