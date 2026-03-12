from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch


@dataclass(frozen=True)
class SelectionResult:
    social_subgraph_idx: int
    aucs: List[float]
    flip: bool  # whether to flip logits for the selected subgraph (AUC < 0.5)


@torch.no_grad()
def extract_subgraph_features(model, loader, device: str) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats = []
    ys = []
    for batch in loader:
        x_node = batch["x_node"].to(device)
        e_edge = batch["e_edge"].to(device)
        U_eigenvec = batch["U_eigenvec"].to(device)
        y = batch["y"].cpu().numpy()
        out = model(x_node, e_edge, social_subgraph_idx=None, U_eigenvec=U_eigenvec)
        # (B,4,6)
        f = out.subgraph_feat.detach().cpu().numpy()
        feats.append(f)
        ys.append(y)
    feats_np = np.concatenate(feats, axis=0)
    y_np = np.concatenate(ys, axis=0)
    return feats_np, y_np


def select_social_subgraph(
    model,
    train_loader,
    val_loader,
    metric: str = "auc",
    threshold: float = 0.5,
    artifact_path: Optional[Union[str, Path]] = None,
) -> SelectionResult:
    """
    对每个子图(6维)训练逻辑回归，在验证集上评估AUC。
    选择规则：
      - 计算 |AUC-0.5| 最大者
      - 若 threshold=0.5 且希望正相关，可把筛选改为 AUC>0.5；这里默认按文档“偏离最大”。
    """
    metric = metric.lower().strip()
    if metric != "auc":
        raise ValueError("Only auc selection is implemented.")

    X_tr, y_tr = extract_subgraph_features(model, train_loader, device=next(model.parameters()).device.type)
    X_va, y_va = extract_subgraph_features(model, val_loader, device=next(model.parameters()).device.type)

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    aucs: List[float] = []
    for g in range(4):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X_tr[:, g, :], y_tr)
        prob = clf.predict_proba(X_va[:, g, :])[:, 1]
        auc = float(roc_auc_score(y_va, prob))
        aucs.append(auc)

    # select subgraph whose AUC deviates most from 0.5
    dev = [abs(a - 0.5) for a in aucs]
    best_idx = int(np.argmax(dev))
    best_auc = aucs[best_idx]
    flip = best_auc < 0.5

    if artifact_path is not None:
        p = Path(artifact_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {"aucs": aucs, "selected": best_idx, "flip": flip},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return SelectionResult(social_subgraph_idx=best_idx, aucs=aucs, flip=flip)

