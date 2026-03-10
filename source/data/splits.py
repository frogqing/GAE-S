from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class SplitIndices:
    train_idx: np.ndarray
    val_idx: np.ndarray


def train_val_split(n: int, val_ratio: float, seed: int, y: Optional[np.ndarray] = None) -> SplitIndices:
    """
    Split dataset into train and validation sets.
    
    If y is provided, performs stratified split to ensure train and val have the same class distribution.
    Otherwise, performs random split.
    
    Args:
        n: Total number of samples
        val_ratio: Ratio of validation samples (0 < val_ratio < 1)
        seed: Random seed for reproducibility
        y: Optional class labels (N,) for stratified splitting
    
    Returns:
        SplitIndices with train_idx and val_idx
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0,1)")
    
    rng = np.random.default_rng(seed)
    
    if y is None:
        # Random split without stratification
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = int(round(n * val_ratio))
        val_idx = idx[:n_val]
        train_idx = idx[n_val:]
    else:
        # Stratified split to maintain class distribution
        if len(y) != n:
            raise ValueError(f"y length ({len(y)}) must match n ({n})")
        
        y = np.asarray(y)
        unique_classes = np.unique(y)
        train_idx_list = []
        val_idx_list = []
        
        # Split each class separately to maintain proportions
        for cls in unique_classes:
            cls_indices = np.where(y == cls)[0]
            rng.shuffle(cls_indices)
            n_cls_val = int(round(len(cls_indices) * val_ratio))
            val_idx_list.extend(cls_indices[:n_cls_val])
            train_idx_list.extend(cls_indices[n_cls_val:])
        
        # Convert to arrays and shuffle to avoid class ordering
        train_idx = np.array(train_idx_list, dtype=np.int64)
        val_idx = np.array(val_idx_list, dtype=np.int64)
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
    
    return SplitIndices(train_idx=train_idx, val_idx=val_idx)

