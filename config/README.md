# GAE-S 模型配置文件说明

## 配置文件格式

本目录包含 GAE-S 模型的超参数配置文件示例。支持 JSON 格式（`.json`）和 YAML 格式（`.yml` 或 `.yaml`）。

## 参数说明

### 模型参数 (Model)

- **`use_high_dim`** (bool, 默认: `true`)
  - 是否在 GCN 后保留高维节点特征
  - `true`: 保留高维特征（维度由 `gcn_out_dim` 决定）
  - `false`: 使用全局平均池化将节点特征压缩为标量（1维）

- **`gcn_out_dim`** (int, 默认: `16`)
  - 当 `use_high_dim=true` 时，GCN 输出的节点特征维度
  - 仅在 `use_high_dim=true` 时生效

- **`dropout_rate`** (float, 默认: `0.5`)
  - Dropout 概率，用于防止过拟合
  - 范围: [0.0, 1.0]

- **`laplacian_norm_type`** (str, 默认: `"symmetric"`)
  - 拉普拉斯矩阵规范化类型
  - 可选值:
    - `"symmetric"`: 对称规范化拉普拉斯 $L_{sym} = I - D^{-1/2} A D^{-1/2}$（推荐，符合论文公式）
    - `"rw"`: 随机游走规范化拉普拉斯 $L_{rw} = I - D^{-1} A$
    - `"none"`: 原始拉普拉斯 $L = D - A$（不规范化）
  - 规范化拉普拉斯矩阵的特征值通常在 [0, 2] 范围内，有利于训练稳定性

### 损失函数参数 (Losses)

- **`recon_loss_type`** (str, 默认: `"IS"`)
  - 重构损失类型
  - 可选值: `"IS"` (Itakura-Saito 散度) 或 `"MSE"` (均方误差)
  - `"IS"` 使用 `beta-divergence-metrics` 包的 `BetaDivLoss(beta=0)`

- **`alpha`** (float, 默认: `1.0`)
  - 分类损失权重（微调阶段）
  - 用于平衡分类损失与重构损失

- **`beta`** (float, 默认: `1.0`)
  - 重构损失权重（微调阶段）
  - 用于平衡分类损失与重构损失

- **`gamma`** (float, 默认: `0.1`)
  - 残差损失权重（微调阶段）
  - 鼓励社交子图去重构非社交子图无法解释的部分

### 优化器参数 (Optimizer)

- **`optimizer`** (str, 默认: `"AdamW"`)
  - 优化器类型
  - 可选值: `"AdamW"`, `"Adam"`, `"SGD"` 等

- **`learning_rate`** (float, 默认: `0.001`)
  - 初始学习率
  - 建议范围: `1e-5` 到 `1e-2`

- **`weight_decay`** (float, 默认: `0.0`)
  - L2 正则化系数（权重衰减）
  - 用于防止过拟合

### 训练参数 (Training)

- **`batch_size`** (int, 默认: `32`)
  - 批大小
  - 根据显存/内存调整

- **`pretrain_epochs`** (int, 默认: `100`)
  - 第一阶段预训练轮数
  - 训练 GCN + 编码器 + 解码器（仅重构损失）

- **`finetune_epochs`** (int, 默认: `50`)
  - 第二阶段微调轮数
  - 冻结解码器，训练编码器 + 分类器（分类 + 重构 + 残差损失）

- **`num_workers`** (int, 默认: `0`)
  - 数据加载器的工作进程数
  - `0` 表示在主进程加载数据

### 数据参数 (Data)

- **`data_path`** (str, 默认: `""`)
  - 数据文件路径（NPZ 格式）
  - NPZ 文件应包含：
    - `x_node`: (N, 5, 4, 1) - 节点特征（5个频段，4个节点）
    - `e_edge`: (N, 5, 6, 1) - 边特征（5个频段，6条边）
    - `y`: (N,) - 标签（可选，预训练时可无）

- **`split_seed`** (int, 默认: `42`)
  - 数据划分的随机种子
  - 用于保证可复现性

- **`val_ratio`** (float, 默认: `0.2`)
  - 验证集比例
  - 范围: (0.0, 1.0)

### 子图选择参数 (Selection)

- **`subgraph_select_metric`** (str, 默认: `"auc"`)
  - 子图选择指标
  - 当前仅支持 `"auc"`

- **`subgraph_select_threshold`** (float, 默认: `0.5`)
  - 子图选择阈值
  - 用于筛选 AUC > 0.5 的子图（若需要正相关）
  - 默认选择 |AUC - 0.5| 最大的子图

### 运行时参数 (Runtime)

- **`device`** (str, 默认: `"cpu"`)
  - 计算设备
  - 可选值: `"cpu"` 或 `"cuda"`（需要 CUDA 支持）

## 使用示例

### 方式1: 命令行指定配置文件

```bash
python -m source.cli_train --config config/config_test.json --data path/to/data.npz
```

### 方式2: 代码中加载

```python
from source.config import load_config, TrainConfig

# 从文件加载
cfg = load_config("config/config_test.json")

# 或使用默认配置
cfg = TrainConfig()
```

## 注意事项

1. 所有参数都是可选的，未指定的参数将使用默认值
2. JSON 文件中不支持注释，如需查看参数说明请参考本 README
3. 配置文件会被自动保存到训练输出目录 `runs/<run_id>/config.json`，便于复现实验
