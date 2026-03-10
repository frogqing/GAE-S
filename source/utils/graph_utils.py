from __future__ import annotations

from typing import Tuple

import numpy as np

# Parent complete graph edges (4 nodes): fixed ordering
# 与 nn_autoencoder.py 中的定义保持一致
PARENT_EDGES: list[tuple[int, int]] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def coh_to_adjacency(e_edge: np.ndarray) -> np.ndarray:
    """
    将边特征（COH）转换为加权邻接矩阵
    
    Args:
        e_edge: 边特征数组，形状为 (..., 6, 1) 或 (..., 6)
                - (N, 5, 6, 1): N个样本，5个频段，6条边
                - (5, 6, 1): 单个样本
                - (6, 1) 或 (6,): 单个频段
    
    Returns:
        adj: 加权邻接矩阵，形状为 (..., 4, 4)
             - (N, 5, 4, 4): N个样本，5个频段
             - (5, 4, 4): 单个样本
             - (4, 4): 单个频段
    """
    # 处理输入形状
    original_shape = e_edge.shape
    if e_edge.ndim == 1:
        # (6,) -> (6, 1)
        e_edge = e_edge.reshape(-1, 1)
    elif e_edge.ndim >= 2 and e_edge.shape[-1] != 1:
        # (..., 6) -> (..., 6, 1)
        e_edge = e_edge.reshape(*e_edge.shape[:-1], -1, 1)
    
    # 获取除最后两维外的所有维度
    prefix_shape = e_edge.shape[:-2]  # (N, 5) 或 (5,) 或 ()
    n_samples = int(np.prod(prefix_shape)) if prefix_shape else 1
    
    # 重塑为 (n_samples, 6, 1)
    e_flat = e_edge.reshape(n_samples, 6, 1)
    
    # 创建邻接矩阵
    adj = np.zeros((n_samples, 4, 4), dtype=e_edge.dtype)
    
    # 将6个COH值填充到对称邻接矩阵
    for i, (u, v) in enumerate(PARENT_EDGES):
        coh_val = e_flat[:, i, 0]  # (n_samples,)
        adj[:, u, v] = coh_val
        adj[:, v, u] = coh_val  # 对称矩阵
    
    # 恢复原始形状
    if prefix_shape:
        adj = adj.reshape(*prefix_shape, 4, 4)
    else:
        adj = adj.reshape(4, 4)
    
    return adj


def laplacian_from_adj_numpy(adj: np.ndarray, norm_type: str = "symmetric") -> np.ndarray:
    """
    计算拉普拉斯矩阵（numpy版本，用于预处理）
    
    Args:
        adj: 邻接矩阵 (..., N, N)
        norm_type: 规范化类型，"symmetric"（对称规范化）、"rw"（随机游走）或 "none"（原始拉普拉斯）
    
    Returns:
        L: 拉普拉斯矩阵 (..., N, N)
    """
    # 获取最后两维（节点数）
    if adj.ndim < 2:
        raise ValueError(f"adj must have at least 2 dimensions, got {adj.ndim}")
    n_nodes = adj.shape[-1]
    prefix_shape = adj.shape[:-2]
    
    # 计算度向量
    deg = adj.sum(axis=-1)  # (..., N)
    
    if norm_type == "none":
        # 原始拉普拉斯: L = D - A
        # 使用 np.diag 的向量化版本
        L = np.zeros_like(adj)
        # 使用高级索引设置对角线
        indices = np.arange(n_nodes)
        if adj.ndim == 2:
            L[indices, indices] = deg
        else:
            # 批量处理
            idx = tuple(np.ogrid[[slice(s) for s in prefix_shape]]) + (indices, indices)
            L[idx] = deg
        L = L - adj
        return L
    
    # 规范化拉普拉斯
    if norm_type == "symmetric":
        # 对称规范化: L_sym = I - D^(-1/2) A D^(-1/2)
        deg_inv_sqrt = np.power(deg + 1e-8, -0.5)
        deg_inv_sqrt = np.where(np.isinf(deg_inv_sqrt), 0.0, deg_inv_sqrt)
        
        # 向量化计算: D^(-1/2) A D^(-1/2)
        # 使用广播和矩阵乘法
        if adj.ndim == 2:
            # 单个矩阵
            D_inv_sqrt = np.diag(deg_inv_sqrt)
            L = np.eye(n_nodes, dtype=adj.dtype) - D_inv_sqrt @ adj @ D_inv_sqrt
        else:
            # 批量处理
            n_samples = int(np.prod(prefix_shape))
            adj_flat = adj.reshape(n_samples, n_nodes, n_nodes)
            deg_flat = deg_inv_sqrt.reshape(n_samples, n_nodes)
            L_flat = np.zeros_like(adj_flat)
            
            for i in range(n_samples):
                D_inv_sqrt = np.diag(deg_flat[i])
                L_flat[i] = np.eye(n_nodes, dtype=adj.dtype) - D_inv_sqrt @ adj_flat[i] @ D_inv_sqrt
            
            L = L_flat.reshape(*prefix_shape, n_nodes, n_nodes)
        
    elif norm_type == "rw":
        # 随机游走规范化: L_rw = I - D^(-1) A
        deg_inv = np.power(deg + 1e-8, -1.0)
        deg_inv = np.where(np.isinf(deg_inv), 0.0, deg_inv)
        
        if adj.ndim == 2:
            # 单个矩阵
            D_inv = np.diag(deg_inv)
            L = np.eye(n_nodes, dtype=adj.dtype) - D_inv @ adj
        else:
            # 批量处理
            n_samples = int(np.prod(prefix_shape))
            adj_flat = adj.reshape(n_samples, n_nodes, n_nodes)
            deg_flat = deg_inv.reshape(n_samples, n_nodes)
            L_flat = np.zeros_like(adj_flat)
            
            for i in range(n_samples):
                D_inv = np.diag(deg_flat[i])
                L_flat[i] = np.eye(n_nodes, dtype=adj.dtype) - D_inv @ adj_flat[i]
            
            L = L_flat.reshape(*prefix_shape, n_nodes, n_nodes)
    else:
        raise ValueError(f"Unknown norm_type: {norm_type}, must be 'symmetric', 'rw', or 'none'")
    
    return L


def compute_laplacian_eigenvec(adj: np.ndarray, norm_type: str = "symmetric") -> np.ndarray:
    """
    计算拉普拉斯矩阵的特征值分解，返回特征向量矩阵U
    
    Args:
        adj: 邻接矩阵 (..., 4, 4)
        norm_type: 规范化类型
    
    Returns:
        U: 特征向量矩阵 (..., 4, 4)，列是特征向量，按特征值升序排列
    """
    # 计算拉普拉斯矩阵
    L = laplacian_from_adj_numpy(adj, norm_type=norm_type)
    
    # 获取形状
    if L.ndim == 2:
        # 单个矩阵
        _, U = np.linalg.eigh(L)
        return U
    else:
        # 批量处理
        prefix_shape = L.shape[:-2]
        n_samples = int(np.prod(prefix_shape))
        L_flat = L.reshape(n_samples, 4, 4)
        
        U_list = []
        for i in range(n_samples):
            _, U_i = np.linalg.eigh(L_flat[i])
            U_list.append(U_i)
        
        U = np.stack(U_list, axis=0)  # (n_samples, 4, 4)
        return U.reshape(*prefix_shape, 4, 4)
