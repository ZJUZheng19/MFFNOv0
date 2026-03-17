"""
models/mf_fno.py
----------------
Multi-Fidelity Fourier Neural Operator – top-level assembler.

All operator arithmetic lives in NeuralOperator; this file only wires the
three branches together and provides the training / UQ interface.

Architecture
------------

    Input x  (B, 6, L)
        │
        ├──► LF_FNO.forward_with_hidden()
        │         │
        │      u_lf (B,1,L)   hidden (B,W,L)
        │         │                │
        │    CorrelationNet(u_lf, hidden)
        │         │
        │      α (B,1,L)   β (B,1,L)
        │
        └──► HF_FNO.forward(x_full, u_lf)
                  │
               Δu (B,1,L)
        │
    u_hf = α ⊙ u_lf + β + Δu      (B,1,L)

Training stages
---------------
Stage 1  Pre-train LF_FNO on XFoil data.
         Only ``lf_branch`` parameters are updated.
Stage 2  Freeze LF_FNO; fine-tune CorrelationNet + HF_FNO on ADflow data.
Stage 3  End-to-end fine-tuning (all parameters, low LR).

NeuralOperator / PyTorch interface
-----------------------------------
``MF_FNO`` is a plain ``nn.Module`` (not a ``BaseModel`` subclass).
``LF_FNO`` / ``HF_FNO`` are registered as sub-modules, so their parameters
appear in ``self.parameters()`` and are properly handled by optimisers,
``state_dict()``, etc.

MC-Dropout UQ
--------------
Dropout is embedded in each branch via ``channel_mlp_dropout``.  During
inference, ``mc_predict()`` keeps ``model.train()`` active for N passes and
returns (mean, std) over the sample axis.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from config              import ModelConfig
from models.lf_fno       import LF_FNO
from models.correlation_net import CorrelationNet
from models.hf_fno       import HF_FNO


class MF_FNO(nn.Module):
    """
    Multi-Fidelity FNO assembled from NeuralOperator components.

    Parameters
    ----------
    cfg : ModelConfig  (from config.py)
    """

    def __init__(self, cfg: ModelConfig = None):
        super().__init__()
        if cfg is None:
            cfg = ModelConfig()
        self.cfg = cfg

        # ── Three branches ────────────────────────────────────────────
        self.lf_branch = LF_FNO(
            in_channels   = cfg.in_channels,
            hidden        = cfg.lf_hidden,
            n_modes       = cfg.lf_n_modes,
            n_layers      = cfg.lf_n_layers,
            dropout_p     = cfg.dropout_p,
            factorization = cfg.lf_factorization,
            rank          = cfg.lf_rank,
        )

        self.corr_net = CorrelationNet(
            lf_hidden  = cfg.lf_hidden,
            n_modes    = cfg.corr_n_modes,
            n_layers   = cfg.corr_n_layers,
            dropout_p  = cfg.dropout_p,
        )

        self.hf_branch = HF_FNO(
            in_channels = cfg.in_channels,   # HF_FNO adds +1 internally
            hidden      = cfg.hf_hidden,
            n_modes     = cfg.hf_n_modes,
            n_layers    = cfg.hf_n_layers,
            dropout_p   = cfg.dropout_p,
            rank        = cfg.hf_rank,
        )

    # ══════════════════════════════════════════════════════════════════
    # Forward passes
    # ══════════════════════════════════════════════════════════════════

    def forward_lf(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        LF branch only.  Used during Stage-1 pre-training.

        Returns (u_lf, hidden).
        """
        return self.lf_branch.forward_with_hidden(x)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Full multi-fidelity forward pass.

        Parameters
        ----------
        x : (B, in_channels, L)

        Returns
        -------
        dict with keys:
            u_hf  : (B,1,L)  final HF prediction
            u_lf  : (B,1,L)  LF prediction  (auxiliary loss target)
            alpha : (B,1,L)  cross-fidelity scale
            beta  : (B,1,L)  cross-fidelity offset
            delta : (B,1,L)  TFNO residual correction
        """
        # ① LF prediction + latent state (NeuralOperator FNO internals)
        u_lf, hidden = self.lf_branch.forward_with_hidden(x)

        # ② Cross-fidelity correlation (NeuralOperator FNOBlocks + ChannelMLP)
        alpha, beta = self.corr_net(u_lf, hidden)

        # ③ Residual correction (NeuralOperator TFNO)
        delta = self.hf_branch(x, u_lf)

        # ④ Composite output:  u_hf = α·u_lf + β + Δu
        u_hf = alpha * u_lf + beta + delta

        return {
            "u_hf"  : u_hf,
            "u_lf"  : u_lf,
            "alpha" : alpha,
            "beta"  : beta,
            "delta" : delta,
        }

    # ══════════════════════════════════════════════════════════════════
    # MC-Dropout uncertainty quantification
    # ══════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def mc_predict(self,
                   x:         torch.Tensor,
                   n_samples: int = 30
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Monte Carlo Dropout inference.

        Dropout is embedded in each FNO branch via ``channel_mlp_dropout``.
        Keeping ``model.train()`` active re-enables it during inference.

        Returns
        -------
        mean : (B,1,L)   mean prediction over MC samples
        std  : (B,1,L)   epistemic uncertainty (sample standard deviation)
        """
        self.train()    # activate all Dropout layers
        preds = [self.forward(x)["u_hf"] for _ in range(n_samples)]
        self.eval()
        preds = torch.stack(preds, dim=0)   # (S, B, 1, L)
        return preds.mean(dim=0), preds.std(dim=0)

    # ══════════════════════════════════════════════════════════════════
    # Freeze / unfreeze helpers for staged training
    # ══════════════════════════════════════════════════════════════════

    def freeze_lf(self) -> None:
        """
        Freeze LF branch before Stage-2 HF fine-tuning.
        Stops gradients flowing back into ``lf_branch``.
        """
        for p in self.lf_branch.parameters():
            p.requires_grad_(False)
        print("[MF_FNO] LF branch frozen.")

    def unfreeze_lf(self) -> None:
        """Unfreeze LF branch for Stage-3 end-to-end fine-tuning."""
        for p in self.lf_branch.parameters():
            p.requires_grad_(True)
        print("[MF_FNO] LF branch unfrozen.")

    # ══════════════════════════════════════════════════════════════════
    # Utility
    # ══════════════════════════════════════════════════════════════════

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def param_breakdown(self) -> Dict[str, int]:
        """Return parameter counts per branch for logging."""
        return {
            "lf_branch":   sum(p.numel() for p in self.lf_branch.parameters()),
            "corr_net":    sum(p.numel() for p in self.corr_net.parameters()),
            "hf_branch":   sum(p.numel() for p in self.hf_branch.parameters()),
        }
