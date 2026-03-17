"""
models/hf_fno.py
----------------
High-Fidelity residual FNO branch, built on ``neuralop.models.TFNO``.

Purpose
-------
Predicts the residual

    Δu = u_HF  −  (α · u_LF + β)

given the original 6-channel input features concatenated with u_LF as a
7th channel.  The residual formulation means:
  1. The target magnitude is small → faster convergence with scarce HF data.
  2. If zero HF samples are provided, the whole MF-FNO gracefully degrades
     to the correlated LF output (α · u_LF + β).

Why TFNO (Tucker-factorised FNO)?
----------------------------------
The HF training set is tiny (≈ 10-50 samples).  A full-rank FNO would
heavily overfit.  TFNO with ``rank=0.1`` has roughly 10 % of the weight
parameters of an equivalent FNO, providing strong implicit regularisation
without any other regularisation tricks.  This mirrors the recommendation
in the NeuralOperator docs:

    "Set rank to a float < 1.0 when using TFNO."

NeuralOperator TFNO kwargs used
---------------------------------
    n_modes              = hf_n_modes
    in_channels          = in_channels + 1   (6 + u_lf = 7)
    out_channels         = 1
    hidden_channels      = hf_hidden
    n_layers             = hf_n_layers
    positional_embedding = None
    factorization        = "Tucker"   (TFNO default)
    rank                 = hf_rank    (0.1 default)
    channel_mlp_dropout  = dropout_p
    norm                 = "instance_norm"
"""

import torch

from neuralop.models import TFNO


class HF_FNO(TFNO):
    """
    High-Fidelity residual TFNO branch.

    Inherits everything from ``neuralop.models.TFNO``.
    No new parameters; the only addition is the ``forward`` override that
    concatenates u_lf to the input before passing through TFNO.

    Parameters
    ----------
    in_channels  : feature channels of the *original* input (default 6)
    hidden       : latent channel width
    n_modes      : Fourier modes per dimension, e.g. (24,) for 1-D
    n_layers     : number of TFNO spectral-conv blocks
    dropout_p    : channel-MLP dropout
    rank         : Tucker rank fraction (0.1 → ~10 % of FNO params)
    """

    def __init__(self,
                 in_channels: int   = 6,
                 hidden:      int   = 64,
                 n_modes:     tuple = (24,),
                 n_layers:    int   = 4,
                 dropout_p:   float = 0.10,
                 rank:        float = 0.1):

        super().__init__(
            n_modes              = n_modes,
            in_channels          = in_channels + 1,  # +1 for u_lf channel
            out_channels         = 1,
            hidden_channels      = hidden,
            n_layers             = n_layers,
            positional_embedding = None,
            norm                 = "instance_norm",
            use_channel_mlp      = True,
            channel_mlp_dropout  = dropout_p,
            factorization        = "Tucker",
            rank                 = rank,
        )

    # ------------------------------------------------------------------

    def forward(self,                          # type: ignore[override]
                x_full: torch.Tensor,
                u_lf:   torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_full : (B, in_channels, L)   original 6-channel input features
        u_lf   : (B, 1, L)             LF Cp prediction

        Returns
        -------
        delta : (B, 1, L)  residual Δu
        """
        # Concatenate along channel dimension before feeding to TFNO
        inp = torch.cat([x_full, u_lf], dim=1)    # (B, in_channels+1, L)

        # Delegate to TFNO's standard forward (lifting → fno_blocks → projection)
        return super().forward(inp)                # (B, 1, L)
