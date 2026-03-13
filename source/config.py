from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import json


@dataclass
class TrainConfig:
    # model
    use_high_dim: bool = True
    gcn_out_dim: int = 16
    # 改进1：节点特征维度/MLP 策略（默认关闭以保持兼容）
    use_simple_node_dim: bool = False  # 是否启用“同维节点特征策略”
    # 可选: "keep_mlp_same_dim"（保留 MLP, 最终维度与输入一致）|"remove_mlp_scalar_gcn"（删除 MLP, 仅标量谱卷积）
    simple_node_dim_mode: str = "keep_mlp_same_dim"
    dropout_rate: float = 0.5
    laplacian_norm_type: str = "symmetric"  # "symmetric" | "rw" | "none"

    # losses
    recon_loss_type: str = "IS"  # "IS" | "MSE"
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.1

    # optimizer
    optimizer: str = "AdamW"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0

    # training
    batch_size: int = 32
    pretrain_epochs: int = 100
    finetune_epochs: int = 50
    freeze_decoder_in_finetune: bool = False  # 是否在finetune阶段冻结解码器
    num_workers: int = 0

    # data
    data_path: str = ""
    split_seed: int = 42
    val_ratio: float = 0.2

    # selection
    subgraph_select_metric: str = "auc"
    subgraph_select_threshold: float = 0.5

    # runtime
    device: str = "cpu"


def _coerce_to_config(d: Dict[str, Any]) -> TrainConfig:
    field_names = set(TrainConfig.__dataclass_fields__.keys())  # type: ignore[attr-defined]
    filtered = {k: v for k, v in d.items() if k in field_names}
    return TrainConfig(**filtered)


def load_config(path: Union[str, Path]) -> TrainConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".json"}:
        return _coerce_to_config(json.loads(text))
    if path.suffix.lower() in {".yml", ".yaml"}:
        # avoid hard-depending on pyyaml; parse minimal YAML via json if user uses JSON.
        try:
            import yaml  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "YAML config requires PyYAML. Install it or use JSON config."
            ) from e
        return _coerce_to_config(yaml.safe_load(text) or {})
    raise ValueError(f"Unsupported config extension: {path.suffix}")


def save_config(cfg: TrainConfig, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".json"}:
        path.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
        return
    if path.suffix.lower() in {".yml", ".yaml"}:
        try:
            import yaml  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "YAML config requires PyYAML. Install it or use JSON config."
            ) from e
        path.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=True), encoding="utf-8")
        return
    raise ValueError(f"Unsupported config extension: {path.suffix}")

