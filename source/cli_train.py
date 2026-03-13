from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .config import TrainConfig, load_config, save_config
from .data.dataset import GAESDataset
from .data.splits import train_val_split
from .models.gae_s import GAESModel
from .subgraph_selection import select_social_subgraph
from .trainer.engine import Trainer
from .utils.device import resolve_device
from .utils.logging import setup_logging
from .utils.paths import make_run_paths
from .utils.seed import seed_everything


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GAE-S training CLI")
    p.add_argument("--config", type=str, default="", help="config path (.json/.yml). If empty, use defaults.")
    p.add_argument("--data", type=str, required=True, help="dataset npz path with x_node/e_edge/y")
    p.add_argument("--stage", type=str, default="all", choices=["pretrain", "finetune", "all"])
    p.add_argument("--device", type=str, default="cpu", help="cpu|cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_root", type=str, default="runs")
    p.add_argument("--run_id", type=str, default="")
    p.add_argument("--social_idx", type=int, default=-1, help="use fixed social subgraph idx (0..3). -1 means auto select after pretrain.")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    seed_everything(args.seed)

    cfg = TrainConfig()
    if args.config:
        cfg = load_config(args.config)
    cfg.data_path = args.data
    cfg.device = resolve_device(args.device)

    run_paths = make_run_paths(root=args.run_root, run_id=(args.run_id or None))
    logger = setup_logging(run_paths.log_file)
    save_config(cfg, run_paths.config_file)
    logger.info(f"Run dir: {run_paths.run_dir}")
    logger.info(f"Device: {cfg.device}")

    dataset = GAESDataset(cfg.data_path, supervised=True, laplacian_norm_type=cfg.laplacian_norm_type)
    # Use stratified split to maintain class distribution in train/val sets
    split = train_val_split(len(dataset), val_ratio=cfg.val_ratio, seed=cfg.split_seed, y=dataset.y)

    model = GAESModel(
        use_high_dim=cfg.use_high_dim,
        gcn_out_dim=cfg.gcn_out_dim,
        dropout_rate=cfg.dropout_rate,
        use_simple_node_dim=cfg.use_simple_node_dim,
        simple_node_dim_mode=cfg.simple_node_dim_mode,
        laplacian_norm_type=cfg.laplacian_norm_type,
    )
    trainer = Trainer(model=model, cfg=cfg, logger=logger, run_paths=run_paths)

    social_idx = None
    if args.stage in {"pretrain", "all"}:
        trainer.pretrain(dataset, split.train_idx, split.val_idx)

        if args.stage in {"finetune", "all"}:
            if args.social_idx >= 0:
                social_idx = int(args.social_idx)
                logger.info(f"Using fixed social_idx={social_idx}")
            else:
                # auto select using logistic regression AUC
                train_loader, val_loader = trainer._dataloaders(dataset, split.train_idx, split.val_idx)  # noqa: SLF001
                sel = select_social_subgraph(
                    model=trainer.model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    metric=cfg.subgraph_select_metric,
                    threshold=cfg.subgraph_select_threshold,
                    artifact_path=run_paths.artifacts_dir / "subgraph_selection.json",
                )
                social_idx = sel.social_subgraph_idx
                # record whether we should flip logits for this social subgraph
                trainer.model.flip_social_logit = sel.flip
                logger.info(
                    f"Selected social subgraph idx={social_idx}, aucs={sel.aucs}, flip={sel.flip}"
                )

            trainer.finetune(dataset, split.train_idx, split.val_idx, social_subgraph_idx=social_idx)


if __name__ == "__main__":
    main()

