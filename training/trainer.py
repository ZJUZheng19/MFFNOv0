"""
training/trainer.py
--------------------
Three-stage curriculum trainer for MF-FNO.

Stage 1 – Pre-train LF branch on the large XFoil dataset.
    Optimised parameters : LF branch only
    Dataset              : XFoilDataset (LF)
    Loss                 : data term + λ_lf auxiliary

Stage 2 – Fine-tune with HF data, LF branch frozen.
    Optimised parameters : CorrelationNet + HF branch
    Dataset              : ADflowDataset (HF)
    Loss                 : full physics-informed loss

Stage 3 – End-to-end fine-tuning (optional, low learning rate).
    Optimised parameters : all parameters
    Dataset              : ADflowDataset (HF)
    Loss                 : full physics-informed loss

Design notes (NeuralOperator convention)
-----------------------------------------
NeuralOperator provides a generic ``Trainer`` class in ``neuralop.training``.
This trainer is domain-specific (3-stage curriculum, freeze/unfreeze) so we
implement it from scratch, but follow the same interface convention:

    trainer.train(loader)     – run one stage
    trainer.evaluate(loader)  – return metric dict

Checkpoints
-----------
The best model per stage is saved to ``{save_dir}/stage{k}_best.pth``.
A training log CSV is written to ``{save_dir}/train.csv``.
"""

import csv
import logging
import os
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from config          import Config
from models.mf_fno   import MF_FNO
from training.loss   import PhysicsInformedLoss

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_loader(dataset: Dataset,
                 batch_size: int,
                 shuffle: bool = True,
                 seed: int = 42) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=shuffle, drop_last=False,
                      generator=g if shuffle else None,
                      num_workers=0, pin_memory=True)


def _rel_l2_numpy(pred, target) -> float:
    """Scalar relative L2 for logging (NumPy, not autograd)."""
    diff = pred - target
    return float((diff ** 2).sum() ** 0.5 / ((target ** 2).sum() ** 0.5 + 1e-8))


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class MF_FNO_Trainer:
    """
    Three-stage curriculum trainer.

    Parameters
    ----------
    model   : MF_FNO instance
    cfg     : Config dataclass
    device  : torch device string (auto-detected if None)
    """

    def __init__(self,
                 model:  MF_FNO,
                 cfg:    Config,
                 device: Optional[str] = None):
        self.model = model
        self.cfg   = cfg
        self._cp_mean: float = 0.0
        self._cp_std: float = 1.0

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        # Physics-informed loss (shared across stages)
        lc = cfg.loss
        self.criterion = PhysicsInformedLoss(
            lam_cl     = lc.lam_cl,
            lam_kutta  = lc.lam_kutta,
            lam_smooth = lc.lam_smooth,
        )

        # Persistent history for plotting
        self.history: Dict[str, list] = {
            "stage": [], "epoch": [], "train_loss": [], "val_loss": []
        }

        # Prepare output directories
        Path(cfg.paths.save_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.paths.plot_dir).mkdir(parents=True, exist_ok=True)

        self._csv_path = Path(cfg.paths.save_dir) / "train.csv"
        self._init_csv()

        log.info("MF_FNO_Trainer ready | device=%s | params=%d",
                 self.device, model.trainable_params())

    # ══════════════════════════════════════════════════════════════════
    # Stage runners
    # ══════════════════════════════════════════════════════════════════

    def train_stage1(self, lf_dataset: Dataset) -> None:
        """Pre-train the LF branch on XFoil data."""
        tc = self.cfg.train
        log.info("═══ Stage 1: LF pre-training (%d epochs) ═══", tc.stage1_epochs)

        # Only optimise LF branch parameters
        self.model.unfreeze_lf()
        params = list(self.model.lf_branch.parameters())

        self._run_stage(
            stage_id   = 1,
            params     = params,
            dataset    = lf_dataset,
            n_epochs   = tc.stage1_epochs,
            lr         = tc.stage1_lr,
            batch_size = tc.stage1_batch,
            wd         = tc.stage1_wd,
            lf_mode    = True,           # use forward_lf instead of forward
        )

    def train_stage2(self, hf_dataset: Dataset) -> None:
        """Fine-tune CorrelationNet + HF branch with LF frozen."""
        tc = self.cfg.train
        log.info("═══ Stage 2: HF fine-tuning (%d epochs) ═══", tc.stage2_epochs)

        self.model.freeze_lf()
        params = (list(self.model.corr_net.parameters())
                  + list(self.model.hf_branch.parameters()))

        self._run_stage(
            stage_id   = 2,
            params     = params,
            dataset    = hf_dataset,
            n_epochs   = tc.stage2_epochs,
            lr         = tc.stage2_lr,
            batch_size = tc.stage2_batch,
            wd         = tc.stage2_wd,
            lf_mode    = False,
        )

    def train_stage3(self, hf_dataset: Dataset) -> None:
        """End-to-end fine-tuning (all parameters, low LR)."""
        tc = self.cfg.train
        log.info("═══ Stage 3: E2E fine-tuning (%d epochs) ═══", tc.stage3_epochs)

        self.model.unfreeze_lf()
        params = list(self.model.parameters())

        self._run_stage(
            stage_id   = 3,
            params     = params,
            dataset    = hf_dataset,
            n_epochs   = tc.stage3_epochs,
            lr         = tc.stage3_lr,
            batch_size = tc.stage3_batch,
            wd         = tc.stage3_wd,
            lf_mode    = False,
        )

    # ══════════════════════════════════════════════════════════════════
    # Core training loop (shared by all stages)
    # ══════════════════════════════════════════════════════════════════

    def _run_stage(self,
                   stage_id:   int,
                   params:     list,
                   dataset:    Dataset,
                   n_epochs:   int,
                   lr:         float,
                   batch_size: int,
                   wd:         float,
                   lf_mode:    bool) -> None:
        """
        Inner training loop used by all three stage runners.

        Parameters
        ----------
        lf_mode : if True, call model.forward_lf (Stage 1);
                  otherwise call model.forward (Stages 2 & 3).
        """
        loader = _make_loader(dataset, batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)

        if self.cfg.train.use_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max   = n_epochs,
                eta_min = self.cfg.train.eta_min,
            )
        else:
            scheduler = None

        best_loss = float("inf")
        ckpt_name = f"stage{stage_id}_best.pth"

        for epoch in range(1, n_epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            for feat, cp_n, x in loader:
                feat = feat.to(self.device)   # (B, 6, L)
                cp_n = cp_n.to(self.device)   # (B, 1, L)
                x    = x.to(self.device)      # (B, L)

                optimizer.zero_grad()

                if lf_mode:
                    # Stage 1: only LF branch, predict u_lf
                    u_lf, _ = self.model.forward_lf(feat)
                    loss_dict = self.criterion(u_lf, cp_n, x)
                else:
                    out = self.model(feat)
                    # Primary HF loss
                    loss_dict = self.criterion(out["u_hf"], cp_n, x)
                    # Auxiliary LF regularisation
                    lf_loss = self.criterion(out["u_lf"], cp_n, x)["data"]
                    loss_dict["total"] = (loss_dict["total"]
                                         + self.cfg.loss.lam_lf * lf_loss)

                loss_dict["total"].backward()
                # Gradient clipping (stabilises complex-weight updates)
                nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()

                epoch_loss += loss_dict["total"].item()

            epoch_loss /= max(len(loader), 1)

            if scheduler is not None:
                scheduler.step()

            # ── Logging ───────────────────────────────────────────────
            if epoch % max(1, n_epochs // 20) == 0 or epoch == n_epochs:
                log.info("  Stage %d | epoch %4d/%4d | loss=%.6f | lr=%.2e",
                         stage_id, epoch, n_epochs, epoch_loss,
                         optimizer.param_groups[0]["lr"])

            self._log_csv(stage_id, epoch, epoch_loss, epoch_loss)
            self.history["stage"].append(stage_id)
            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(epoch_loss)
            self.history["val_loss"].append(epoch_loss)

            # ── Checkpoint best ───────────────────────────────────────
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                self._save_checkpoint(ckpt_name)

        log.info("  Stage %d done. Best loss=%.6f", stage_id, best_loss)
        # Restore best weights for next stage
        self._load_checkpoint(ckpt_name)

    # ══════════════════════════════════════════════════════════════════
    # Evaluation
    # ══════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def evaluate(self,
                 dataset:   Dataset,
                 label:     str = "",
                 use_uq:    bool = True) -> dict:
        """
        Evaluate on a dataset.

        Returns a dict with lists of per-sample predictions (for plotting).
        """
        self.model.eval()
        loader = _make_loader(dataset, batch_size=16, shuffle=False)

        all_pred, all_true, all_x = [], [], []
        all_mean, all_std         = [], []

        for feat, cp_n, x in loader:
            feat = feat.to(self.device)
            cp_n = cp_n.to(self.device)
            x    = x.to(self.device)

            if use_uq:
                mean, std = self.model.mc_predict(
                    feat, n_samples=self.cfg.eval.mc_samples)
                all_mean.append(mean.cpu())
                all_std.append(std.cpu())
            else:
                out  = self.model(feat)
                all_mean.append(out["u_hf"].cpu())
                all_std.append(torch.zeros_like(out["u_hf"]).cpu())

            all_pred.append(all_mean[-1])
            all_true.append(cp_n.cpu())
            all_x.append(x.cpu())

        pred = torch.cat(all_pred, dim=0)   # (N, 1, L)
        true = torch.cat(all_true, dim=0)
        xs   = torch.cat(all_x,   dim=0)

        rel_l2 = _rel_l2_numpy(pred.numpy(), true.numpy())
        log.info("  [%s] Relative L2 = %.4f", label, rel_l2)

        return {
            "pred":   pred,
            "true":   true,
            "x":      xs,
            "mean":   torch.cat(all_mean, dim=0),
            "std":    torch.cat(all_std,  dim=0),
            "rel_l2": rel_l2,
            "label":  label,
        }

    # ══════════════════════════════════════════════════════════════════
    # Checkpoint helpers
    # ══════════════════════════════════════════════════════════════════

    def _save_checkpoint(self, name: str) -> None:
        path = Path(self.cfg.paths.save_dir) / name
        torch.save({
            "model_state": self.model.state_dict(),
            "model_cfg":   self.model.cfg,
            "cp_mean": self._cp_mean,  # ← 新增
            "cp_std": self._cp_std,  # ← 新增
        }, str(path))

    def _load_checkpoint(self, name: str) -> None:
        path = Path(self.cfg.paths.save_dir) / name
        if path.exists():
            ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
            if "_metadata" in ckpt["model_state"]:
                del ckpt["model_state"]["_metadata"]
            self.model.load_state_dict(ckpt["model_state"])

    def save_final(self, name: str = "mf_fno_final.pth") -> None:
        """Save the final model for deployment / inference."""
        self._save_checkpoint(name)
        log.info("Final model saved → %s/%s",
                 self.cfg.paths.save_dir, name)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str,
                        cfg: Config) -> "MF_FNO_Trainer":
        """Restore a trainer from a checkpoint file."""
        ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = MF_FNO(cfg=ckpt["model_cfg"])
        model.load_state_dict(ckpt["model_state"])
        return cls(model=model, cfg=cfg)

    # ══════════════════════════════════════════════════════════════════
    # CSV logging
    # ══════════════════════════════════════════════════════════════════

    def _init_csv(self) -> None:
        with open(self._csv_path, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["stage", "epoch", "train_loss", "val_loss"])

    def _log_csv(self, stage, epoch, train_loss, val_loss) -> None:
        with open(self._csv_path, "a", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([stage, epoch, f"{train_loss:.6f}", f"{val_loss:.6f}"])
