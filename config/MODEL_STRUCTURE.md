# GAE-S 模型架构详细说明

## 目录
1. [整体架构概览](#整体架构概览)
2. [第一阶段：单频段GCN分支](#第一阶段单频段gcn分支)
3. [多频段聚合](#多频段聚合)
4. [第二阶段：非负图自编码器](#第二阶段非负图自编码器)
5. [第三阶段：分类器](#第三阶段分类器)
6. [use_high_dim 两种模式对比](#use_high_dim-两种模式对比)

---

## 整体架构概览

GAE-S 模型采用三阶段设计：

```
输入: x_node (B,5,4,1), e_edge (B,5,6,1)
  ↓
[阶段1] MultiBandGCN: 5个并行频段分支
  ↓ H (B,5,4,d_node), E (B,5,6,1)
[阶段2] NonNegEncoder → 4个子图 (B,4,6)
  ↓
[阶段2] NonNegDecoder → 重构父图 H_hat, E_hat
  ↓
[阶段3] SubgraphClassifier (仅选定的社交子图)
  ↓
输出: logits (B,2), H_hat (B,5,4,1), E_hat (B,5,6,1)
```

---

## 第一阶段：单频段GCN分支

### 输入输出

- **输入**: `x_node` (B, 4, 1) - 单个频段的节点特征（PSD）
- **输出**: 
  - `use_high_dim=True`: (B, 4, d) - d维节点特征（d = `gcn_out_dim`，默认16）
  - `use_high_dim=False`: (B, 4, 1) - 标量节点特征

### 网络结构（BandGCN）

#### 1. MLP 升维层

```python
MLP-1: Linear(1 → 4) + ReLU
MLP-2: Linear(4 → 8) + ReLU
Dropout(p=0.5)
```

**维度变化**: (B, 4, 1) → (B, 4, 4) → (B, 4, 8)

#### 2. 第一层谱图卷积

**精确谱卷积（BandSpectralConv）**:
- 对固定4节点完全图的拉普拉斯矩阵 $L$ 进行特征分解：
  $$L = U \Lambda U^T$$
- **拉普拉斯矩阵类型**（由 `laplacian_norm_type` 配置）:
  - `"symmetric"`（默认，推荐）: 对称规范化拉普拉斯
    $$L_{sym} = I - D^{-1/2} A D^{-1/2}$$
  - `"rw"`: 随机游走规范化拉普拉斯
    $$L_{rw} = I - D^{-1} A$$
  - `"none"`: 原始拉普拉斯
    $$L = D - A$$
- 可学习滤波器参数 $\theta \in \mathbb{R}^4$（初始化为全1）
- 卷积操作：
  $$X' = U \cdot \text{diag}(\theta) \cdot U^T \cdot X$$
- 后接线性层：`Linear(8 → 16)`
- 激活函数：ELU

**维度变化**: (B, 4, 8) → (B, 4, 16)

#### 3. 第二层谱图卷积

- 再次应用精确谱卷积（滤波器参数独立）
- 线性层（可选）：若 `gcn_out_dim != 16`，则 `Linear(16 → gcn_out_dim)`；否则为 Identity
- 激活函数：ELU
- Dropout(p=0.5)

**维度变化**: (B, 4, 16) → (B, 4, d) 或 (B, 4, 16)

#### 4. Readout（仅当 `use_high_dim=False`）

```python
Global Average Pooling: (B, 4, d) → (B, 4, 1)
```

对特征维度求平均，将每个节点的 d 维特征压缩为标量。

### 谱图卷积实现细节

**固定图结构**:
- 4节点完全图（6条边）
- 邻接矩阵 $A \in \{0,1\}^{4 \times 4}$（对角线为0）
- 度矩阵 $D$：对角矩阵，每个节点度为3（完全图）

**拉普拉斯矩阵计算**（由 `laplacian_norm_type` 控制）:
- **对称规范化**（`"symmetric"`，默认）:
  $$L_{sym} = I - D^{-1/2} A D^{-1/2}$$
  - 特征值范围: [0, 2]，有利于训练稳定性
  - 符合论文《A Novel Complex Network-Based Graph Convolutional Network》中的规范化形式
- **随机游走规范化**（`"rw"`）:
  $$L_{rw} = I - D^{-1} A$$
- **原始拉普拉斯**（`"none"`）:
  $$L = D - A$$

**特征分解缓存**:
- 每个频段分支独立缓存 $U$ 矩阵（设备/数据类型感知）
- 滤波器参数 $\theta$ 每个分支独立学习
- 规范化拉普拉斯矩阵的特征分解在首次前向传播时计算并缓存

---

## 多频段聚合

### MultiBandGCN

**结构**: 5个并行的 `BandGCN` 分支，参数独立

**输入**: `x_node` (B, 5, 4, 1)
**输出**: `H` (B, 5, 4, d_node)

**处理流程**:
```python
for b in range(5):
    H[:, b, :, :] = BandGCN_b(x_node[:, b, :, :])
```

每个频段（delta, theta, alpha, beta, gamma）独立提取特征，最终堆叠为 (B, 5, 4, d_node)。

---

## 第二阶段：非负图自编码器

### 编码器（NonNegEncoder）

#### 输入
- `H_parent`: (B, 5, 4, d_node) - 来自GCN的节点特征
- `E_parent`: (B, 5, 6, 1) - 原始边特征（COH）

#### 输出
- `node_s`: (B, 4, 3) - 4个子图，每个3个节点标量
- `edge_s`: (B, 4, 3) - 4个子图，每个3条边标量

#### 子图定义

4个子图为4个三角子网络，每个排除父图的一个节点：

| 子图索引 | 包含节点 | 包含边（父图边索引） |
|---------|---------|-------------------|
| 0       | {1,2,3} | (1,2), (1,3), (2,3) |
| 1       | {0,2,3} | (0,2), (0,3), (2,3) |
| 2       | {0,1,3} | (0,1), (0,3), (1,3) |
| 3       | {0,1,2} | (0,1), (0,2), (1,2) |

#### 参数设计

| 参数名称 | 形状 | 初始值 | 说明 |
|---------|------|--------|------|
| `w_self` | (4, 3, 5, d_node) | 0.2 | 自连接权重（高维模式） |
| `alpha_cross` | (4, 3, 3, 5) | 1.0 | 交叉连接缩放系数 |
| `b_node` | (4, 3) | 0.0 | 节点偏置 |
| `w_edge` | (4, 3, 5) | 0.2 | 边权重 |
| `b_edge` | (4, 3) | 0.0 | 边偏置 |

#### 计算逻辑（高维模式 `use_high_dim=True`）

**节点特征计算**（对每个子图 $g$、子节点 $i$、对应父节点 $p$）：

1. **自连接贡献** $s_{\text{self}}$:
   - 取父节点特征 $h_{p,f} \in \mathbb{R}^d$（所有频段 $f=0..4$）
   - 与权重 $W_{\text{self}}[g,i,f,:] \in \mathbb{R}^d$ 逐元素相乘
   - 在 $d$ 维求和，再在频段维求和，最后在 $d$ 维平均：
     $$s_{\text{self}} = \frac{1}{d} \sum_{f=0}^{4} \sum_{k=0}^{d-1} h_{p,f,k} \cdot W_{\text{self}}[g,i,f,k]$$

2. **交叉连接贡献** $s_{\text{cross}}$:
   - 对子图的3条边，每条边 $j$ 对应父边 $e$：
     - 找到边的邻节点 $u, v$
     - 若子节点 $i$ 是 $u$ 或 $v$，取另一端点特征；否则取两端点平均
     - 将邻节点特征在 $d$ 维平均得标量 $\bar{h}_{\text{nei},f}$
     - 乘以该边的COH值 $c_{f,e}$ 和系数 $\alpha_{\text{cross}}[g,i,j,f]$
   - 累加所有边：
     $$s_{\text{cross}} = \sum_{j=0}^{2} \sum_{f=0}^{4} \bar{h}_{\text{nei},f} \cdot c_{f,e} \cdot \alpha_{\text{cross}}[g,i,j,f]$$

3. **最终节点特征**:
   $$s_{\text{node}}[g,i] = \text{Softplus}(s_{\text{self}} + s_{\text{cross}} + b_{\text{node}}[g,i])$$

**边特征计算**（对每个子图 $g$、子边 $k$、对应父边 $e$）：

$$s_{\text{edge}}[g,k] = \text{Softplus}\left(\sum_{f=0}^{4} W_{\text{edge}}[g,k,f] \cdot c_{f,e} + b_{\text{edge}}[g,k]\right)$$

#### 计算逻辑（低维模式 `use_high_dim=False`）

此时 `d_node = 1`，节点特征已是标量：

1. **自连接贡献**:
   $$s_{\text{self}} = \sum_{f=0}^{4} h_{p,f} \cdot W_{\text{self}}[g,i,f]$$
   （无需平均步骤）

2. **交叉连接贡献**:
   $$s_{\text{cross}} = \sum_{j=0}^{2} \sum_{f=0}^{4} h_{\text{nei},f} \cdot c_{f,e} \cdot \alpha_{\text{cross}}[g,i,j,f]$$
   （直接使用标量特征）

### 解码器（NonNegDecoder）

#### 输入
- `node_s`: (B, 4, 3)
- `edge_s`: (B, 4, 3)

#### 输出
- `H_hat`: (B, 5, 4, 1) - 重构的父图节点特征
- `E_hat`: (B, 5, 6, 1) - 重构的父图边特征

#### 参数设计

| 参数名称 | 形状 | 初始值 | 说明 |
|---------|------|--------|------|
| `w_recon_node` | (4, 3, 5) | 0.2 | 节点还原权重（每个父节点由3个子图贡献） |
| `b_recon_node` | (4, 5) | 0.0 | 节点还原偏置 |
| `w_recon_edge` | (6, 2, 5) | 0.2 | 边还原权重（每条父边由2个子图贡献） |
| `b_recon_edge` | (6, 5) | 0.0 | 边还原偏置 |

#### 计算逻辑

**父节点重构**（对每个父节点 $p$、频段 $f$）：

$$\hat{H}_{p,f} = \text{Softplus}\left(\sum_{k=0}^{2} W_{\text{recon\_node}}[p,k,f] \cdot s_{\text{node}}^{(g_k)} + b_{\text{recon\_node}}[p,f]\right)$$

其中 $g_k$ 为包含节点 $p$ 的3个子图索引。

**父边重构**（对每条父边 $e$、频段 $f$）：

$$\hat{E}_{e,f} = \text{Softplus}\left(\sum_{k=0}^{1} W_{\text{recon\_edge}}[e,k,f] \cdot s_{\text{edge}}^{(g_k)} + b_{\text{recon\_edge}}[e,f]\right)$$

其中 $g_k$ 为包含边 $e$ 的2个子图索引。

### 非负约束

所有编码器/解码器权重通过以下方式保证非负：

1. **Softplus 包装**（推荐）: 参数存储为实数，前向时通过 `F.softplus(weight)` 应用
2. **Clamp**: 每次参数更新后执行 `weight.data.clamp_(min=0.0)`

---

## 第三阶段：分类器

### SubgraphClassifier

**输入**: 选定社交子图的6维特征 (B, 6) = `[node_s[:, idx, :], edge_s[:, idx, :]]`

**结构**:
```python
Linear(6 → 2)  # 输出logits
```

**输出**: `logits` (B, 2) - 二分类logits（社交/非社交）

**激活**: 外部应用 Softmax 得到概率分布

---

## use_high_dim 两种模式对比

### 模式1: `use_high_dim=True`（高维模式）

**特点**:
- GCN输出保持高维特征 (B, 5, 4, d)，其中 d = `gcn_out_dim`（默认16）
- 编码器需要处理高维节点特征，计算更复杂
- 参数更多：`w_self` 形状为 (4, 3, 5, d)

**数据流**:
```
x_node (B,5,4,1)
  → MultiBandGCN → H (B,5,4,16)
  → NonNegEncoder → node_s (B,4,3), edge_s (B,4,3)
  → NonNegDecoder → H_hat (B,5,4,1), E_hat (B,5,6,1)
```

**适用场景**:
- 需要更丰富的节点表征
- 数据量充足，可训练更多参数

### 模式2: `use_high_dim=False`（低维模式）

**特点**:
- GCN输出通过全局平均池化压缩为标量 (B, 5, 4, 1)
- 编码器直接处理标量特征，计算更简单
- 参数更少：`w_self` 形状为 (4, 3, 5)

**数据流**:
```
x_node (B,5,4,1)
  → MultiBandGCN → H (B,5,4,1)  [经过GlobalAvgPool]
  → NonNegEncoder → node_s (B,4,3), edge_s (B,4,3)
  → NonNegDecoder → H_hat (B,5,4,1), E_hat (B,5,6,1)
```

**适用场景**:
- 数据量较小，需要减少参数量
- 计算资源有限
- 希望模型更轻量

### 关键差异总结

| 特性 | `use_high_dim=True` | `use_high_dim=False` |
|------|---------------------|----------------------|
| GCN输出维度 | (B,5,4,d) | (B,5,4,1) |
| 编码器 `w_self` 形状 | (4,3,5,d) | (4,3,5) |
| 节点特征处理 | 高维向量，需平均 | 标量，直接使用 |
| 参数量 | 更多 | 更少 |
| 计算复杂度 | 更高 | 更低 |
| 表征能力 | 更强 | 较弱 |

---

## 完整前向传播流程

```python
# 输入
x_node: (B, 5, 4, 1)  # 5频段，4节点，1维PSD
e_edge: (B, 5, 6, 1)  # 5频段，6条边，1维COH

# 阶段1: GCN特征提取
H = MultiBandGCN(x_node)  # (B, 5, 4, d_node)

# 阶段2: 编码
node_s, edge_s = NonNegEncoder(H, e_edge)  # (B,4,3), (B,4,3)
subgraph_feat = cat([node_s, edge_s], dim=-1)  # (B,4,6)

# 阶段2: 解码
H_hat, E_hat = NonNegDecoder(node_s, edge_s)  # (B,5,4,1), (B,5,6,1)

# 阶段3: 分类（仅选定社交子图）
if social_subgraph_idx is not None:
    logits = SubgraphClassifier(subgraph_feat[:, social_subgraph_idx, :])  # (B,2)
```

---

## 参数统计

### 高维模式 (`use_high_dim=True`, `gcn_out_dim=16`)

- **GCN**: 5个分支 × (MLP + SpectralConv) ≈ 5 × (1×4 + 4×8 + 8×16 + 16×16 + 滤波器4) ≈ **~2,000**
- **编码器**: 4×3×5×16 + 4×3×3×5 + 4×3 + 4×3×5 + 4×3 ≈ **~1,200**
- **解码器**: 4×3×5 + 4×5 + 6×2×5 + 6×5 = **~150**
- **分类器**: 6×2 = **12**
- **总计**: 约 **3,400** 参数

### 低维模式 (`use_high_dim=False`)

- **GCN**: 5个分支 × (MLP + SpectralConv + Readout) ≈ 5 × (1×4 + 4×8 + 8×16 + 16×1 + 滤波器4) ≈ **~700**
- **编码器**: 4×3×5 + 4×3×3×5 + 4×3 + 4×3×5 + 4×3 ≈ **~300**
- **解码器**: 4×3×5 + 4×5 + 6×2×5 + 6×5 = **~150**
- **分类器**: 6×2 = **12**
- **总计**: 约 **1,200** 参数

---

## 注意事项

1. **非负约束**: 编码器/解码器所有权重必须非负，通过 Softplus 或 Clamp 实现
2. **固定图结构**: 4节点完全图结构固定，拉普拉斯矩阵特征分解可缓存
3. **频段独立性**: 5个频段GCN分支参数独立，但结构相同
4. **子图选择**: 预训练后通过逻辑回归在验证集上选择AUC最高的子图作为社交子网络
