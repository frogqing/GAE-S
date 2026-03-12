from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..config import TrainConfig
from ..losses import (
    compute_recon_loss,
    compute_residual_loss,
    compute_total_loss,
    get_recon_loss,
)
from ..metrics import compute_acc, compute_auc
from .checkpoint import CheckpointManager


def _make_optimizer(cfg: TrainConfig, params):
    name = cfg.optimizer.lower().strip()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


class Trainer:
    def __init__(self, model, cfg: TrainConfig, logger, run_paths):
        self.model = model
        self.cfg = cfg
        self.logger = logger
        self.run_paths = run_paths

        self.device = torch.device(cfg.device)
        self.model.to(self.device)

        self.recon_loss_fn = get_recon_loss(cfg.recon_loss_type)
        self.ckpt = CheckpointManager(run_paths.checkpoints_dir)

        self.global_step = 0

    def _dataloaders(self, dataset, train_idx, val_idx):
        train_ds = Subset(dataset, train_idx)
        val_ds = Subset(dataset, val_idx)
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers)
        val_loader = DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False, num_workers=self.cfg.num_workers)
        return train_loader, val_loader

    def pretrain(self, dataset, train_idx, val_idx) -> Dict[str, float]:
        self.logger.info("Stage=pretrain: optimizing gcn+encoder+decoder (classifier unused)")
        self.model.train()
        opt = _make_optimizer(self.cfg, list(self.model.gcn.parameters()) + list(self.model.encoder.parameters()) + list(self.model.decoder.parameters()))
        train_loader, val_loader = self._dataloaders(dataset, train_idx, val_idx)

        last_va = float("nan")
        for epoch in range(self.cfg.pretrain_epochs):
            tr = self._train_one_epoch_pretrain(train_loader, opt)
            va = self._validate_pretrain(val_loader)
            last_va = va
            self.logger.info(f"[pretrain][{epoch+1}/{self.cfg.pretrain_epochs}] train_recon={tr:.6f} val_recon={va:.6f}")
            # enforce nonneg weights if user prefers clamp mode
            self.model.clamp_nonneg_weights_()
            self.global_step += 1
        self.ckpt.save_last(self.model, opt, epoch=self.cfg.pretrain_epochs - 1, global_step=self.global_step, cfg_dict=asdict(self.cfg), social_subgraph_idx=self.model.social_subgraph_idx)
        return {"val_recon_loss": float(last_va)}

    def finetune(self, dataset, train_idx, val_idx, social_subgraph_idx: int) -> Dict[str, float]:
        # reset best trackers for finetune stage
        self.ckpt.best_auc = float("-inf")
        self.ckpt.best_loss = float("inf")
        self.model.set_social_subgraph(social_subgraph_idx)
        
        # 根据超参数决定是否冻结解码器
        if self.cfg.freeze_decoder_in_finetune:
            # 冻结解码器
            for p in self.model.decoder.parameters():
                p.requires_grad = False
            opt_params = list(self.model.encoder.parameters()) + list(self.model.classifier.parameters())
            log_msg = f"Stage=finetune: freeze decoder, optimize encoder+classifier, social_idx={social_subgraph_idx}"
        else:
            # 不冻结解码器，训练所有参数
            # 确保解码器参数可训练
            for p in self.model.decoder.parameters():
                p.requires_grad = True
            opt_params = list(self.model.encoder.parameters()) + list(self.model.decoder.parameters()) + list(self.model.classifier.parameters())
            log_msg = f"Stage=finetune: optimize encoder+decoder+classifier, social_idx={social_subgraph_idx}"
        
        self.logger.info(log_msg)
        opt = _make_optimizer(self.cfg, opt_params)

        train_loader, val_loader = self._dataloaders(dataset, train_idx, val_idx)

        for epoch in range(self.cfg.finetune_epochs):
            tr = self._train_one_epoch_finetune(train_loader, opt, social_subgraph_idx)
            va = self._validate_finetune(val_loader, social_subgraph_idx)
            self.logger.info(
                f"[finetune][{epoch+1}/{self.cfg.finetune_epochs}] "
                f"train_total={tr['total_loss']:.6f} val_total={va['total_loss']:.6f} val_auc={va.get('auc', float('nan')):.4f}"
            )
            # keep decoder weights non-neg if decoder is being trained
            if not self.cfg.freeze_decoder_in_finetune:
                self.model.clamp_nonneg_weights_()
            self.global_step += 1

            self.ckpt.maybe_save_best_auc(va["auc"], self.model, opt, epoch=epoch, global_step=self.global_step, cfg_dict=asdict(self.cfg), social_subgraph_idx=social_subgraph_idx)
            self.ckpt.maybe_save_best_loss(va["total_loss"], self.model, opt, epoch=epoch, global_step=self.global_step, cfg_dict=asdict(self.cfg), social_subgraph_idx=social_subgraph_idx)

        self.ckpt.save_last(self.model, opt, epoch=self.cfg.finetune_epochs - 1, global_step=self.global_step, cfg_dict=asdict(self.cfg), social_subgraph_idx=social_subgraph_idx)
        return {"best_auc": float(self.ckpt.best_auc), "best_loss": float(self.ckpt.best_loss)}

    def _train_one_epoch_pretrain(self, loader, opt) -> float:
        self.model.train()
        total = 0.0
        n = 0
        for batch in loader:
            x_node = batch["x_node"].to(self.device)
            e_edge = batch["e_edge"].to(self.device)
            U_eigenvec = batch["U_eigenvec"].to(self.device)

            out = self.model(x_node, e_edge, social_subgraph_idx=None, U_eigenvec=U_eigenvec)
            loss = compute_recon_loss(self.recon_loss_fn, x_node, e_edge, out.H_hat, out.E_hat)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total += float(loss.item()) * x_node.shape[0]
            n += x_node.shape[0]
        return total / max(n, 1)

    @torch.no_grad()
    def _validate_pretrain(self, loader) -> float:
        self.model.eval()
        total = 0.0
        n = 0
        for batch in loader:
            x_node = batch["x_node"].to(self.device)
            e_edge = batch["e_edge"].to(self.device)
            U_eigenvec = batch["U_eigenvec"].to(self.device)
            out = self.model(x_node, e_edge, social_subgraph_idx=None, U_eigenvec=U_eigenvec)
            loss = compute_recon_loss(self.recon_loss_fn, x_node, e_edge, out.H_hat, out.E_hat)
            total += float(loss.item()) * x_node.shape[0]
            n += x_node.shape[0]
        return total / max(n, 1)

    def _train_one_epoch_finetune(self, loader, opt, social_idx: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n = 0
        for batch in loader:
            x_node = batch["x_node"].to(self.device)
            e_edge = batch["e_edge"].to(self.device)
            U_eigenvec = batch["U_eigenvec"].to(self.device)
            y = batch["y"].to(self.device)

            out = self.model(x_node, e_edge, social_subgraph_idx=social_idx, U_eigenvec=U_eigenvec)
            if out.logits is None:
                raise RuntimeError("Classifier logits not produced; social_idx not set?")
            logits = out.logits
            if getattr(self.model, "flip_social_logit", False):
                logits = -logits
            class_loss = F.cross_entropy(logits, y)
            recon_loss = compute_recon_loss(self.recon_loss_fn, x_node, e_edge, out.H_hat, out.E_hat)
            target_vec = torch.cat([x_node.flatten(1), e_edge.flatten(1)], dim=1)
            residual_loss = compute_residual_loss(self.model.decoder, out.subgraph_feat, social_idx, target_vec)
            loss = compute_total_loss(class_loss, recon_loss, residual_loss, self.cfg.alpha, self.cfg.beta, self.cfg.gamma)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * x_node.shape[0]
            n += x_node.shape[0]
        return {"total_loss": total_loss / max(n, 1)}

    @torch.no_grad()
    def _validate_finetune(self, loader, social_idx: int) -> Dict[str, float]:
        self.model.eval()
        total = 0.0
        n = 0
        probs = []
        y_trues = []
        for batch in loader:
            x_node = batch["x_node"].to(self.device)
            e_edge = batch["e_edge"].to(self.device)
            U_eigenvec = batch["U_eigenvec"].to(self.device)
            y = batch["y"].to(self.device)

            out = self.model(x_node, e_edge, social_subgraph_idx=social_idx, U_eigenvec=U_eigenvec)
            logits = out.logits
            if logits is None:
                raise RuntimeError("Classifier logits not produced; social_idx not set?")
            if getattr(self.model, "flip_social_logit", False):
                logits = -logits
            class_loss = F.cross_entropy(logits, y)
            recon_loss = compute_recon_loss(self.recon_loss_fn, x_node, e_edge, out.H_hat, out.E_hat)
            target_vec = torch.cat([x_node.flatten(1), e_edge.flatten(1)], dim=1)
            residual_loss = compute_residual_loss(self.model.decoder, out.subgraph_feat, social_idx, target_vec)
            loss = compute_total_loss(class_loss, recon_loss, residual_loss, self.cfg.alpha, self.cfg.beta, self.cfg.gamma)

            total += float(loss.item()) * x_node.shape[0]
            n += x_node.shape[0]

            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs.append(p)
            y_trues.append(y.detach().cpu().numpy())

        y_true = np.concatenate(y_trues, axis=0)
        y_prob = np.concatenate(probs, axis=0)
        y_pred = (y_prob >= 0.5).astype(np.int64)
        auc = compute_auc(y_true, y_prob) if (len(np.unique(y_true)) > 1) else float("nan")
        acc = compute_acc(y_true, y_pred)
        return {"total_loss": total / max(n, 1), "auc": float(auc), "acc": float(acc)}

