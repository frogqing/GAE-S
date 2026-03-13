from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .classifier import SubgraphClassifier
from .nn_autoencoder import NonNegDecoder, NonNegEncoder, clamp_nonneg_
from .spectral_gcn import MultiBandGCN


@dataclass(frozen=True)
class ForwardOut:
    node_s: torch.Tensor  # (B,4,3)
    edge_s: torch.Tensor  # (B,4,3)
    subgraph_feat: torch.Tensor  # (B,4,6)
    H_hat: torch.Tensor  # (B,5,4,1)
    E_hat: torch.Tensor  # (B,5,6,1)
    logits: Optional[torch.Tensor]  # (B,2)


class GAESModel(nn.Module):
    def __init__(
        self,
        use_high_dim: bool = True,
        gcn_out_dim: int = 16,
        dropout_rate: float = 0.5,
        use_simple_node_dim: bool = False,
        simple_node_dim_mode: str = "keep_mlp_same_dim",
        n_bands: int = 5,
        enforce_nonneg: str = "softplus",
        laplacian_norm_type: str = "symmetric",
    ):
        super().__init__()
        self.use_high_dim = use_high_dim
        self.use_simple_node_dim = use_simple_node_dim
        self.gcn_out_dim = gcn_out_dim
        self.n_bands = n_bands
        # 在 simple_node_dim 模式下，无论 use_high_dim 是什么，GCN 输出都是 1 维
        if use_simple_node_dim:
            d_node = 1
        else:
            d_node = gcn_out_dim if use_high_dim else 1

        self.gcn = MultiBandGCN(
            n_bands=n_bands,
            use_high_dim=use_high_dim,
            gcn_out_dim=gcn_out_dim,
            dropout_rate=dropout_rate,
            laplacian_norm_type=laplacian_norm_type,
            use_simple_node_dim=use_simple_node_dim,
            simple_node_dim_mode=simple_node_dim_mode,
        )
        self.encoder = NonNegEncoder(d_node=d_node, n_bands=n_bands, enforce_nonneg=enforce_nonneg)
        self.decoder = NonNegDecoder(n_bands=n_bands, enforce_nonneg=enforce_nonneg)
        self.classifier = SubgraphClassifier(in_dim=6, n_classes=2)

        self.social_subgraph_idx: Optional[int] = None  # set after selection
        # whether to flip logits for the selected social subgraph during finetune
        self.flip_social_logit: bool = False

    def set_social_subgraph(self, idx: int) -> None:
        if not (0 <= idx < 4):
            raise ValueError("social_subgraph_idx must be 0..3")
        self.social_subgraph_idx = idx

    def clamp_nonneg_weights_(self) -> None:
        clamp_nonneg_(self.decoder)

    def forward(
        self,
        x_node: torch.Tensor,
        e_edge: torch.Tensor,
        social_subgraph_idx: Optional[int] = None,
        U_eigenvec: Optional[torch.Tensor] = None,
    ) -> ForwardOut:
        """
        x_node: (B,5,4,1)
        e_edge: (B,5,6,1)
        U_eigenvec: (B,5,4,4) 或 None - 预计算的特征向量矩阵
        """
        H = self.gcn(x_node, U_eigenvec=U_eigenvec)  # (B,5,4,d_node)
        node_s, edge_s = self.encoder(H, e_edge)  # (B,4,3),(B,4,3)
        H_hat, E_hat = self.decoder(node_s, edge_s)
        subgraph_feat = torch.cat([node_s, edge_s], dim=-1)  # (B,4,6)

        idx = social_subgraph_idx if social_subgraph_idx is not None else self.social_subgraph_idx
        logits = None
        if idx is not None:
            logits = self.classifier(subgraph_feat[:, idx, :])
        return ForwardOut(
            node_s=node_s,
            edge_s=edge_s,
            subgraph_feat=subgraph_feat,
            H_hat=H_hat,
            E_hat=E_hat,
            logits=logits,
        )

