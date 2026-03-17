"""
models/lf_fno.py
----------------
Low-Fidelity FNO branch, built directly on ``neuralop.models.FNO``.

Design
------
We subclass NeuralOperator's ``FNO`` instead of reimplementing spectral
convolutions from scratch.  The only addition is ``forward_with_hidden()``,
which returns both the final Cp prediction *and* the latent tensor produced
by ``fno_blocks`` (before the projection ChannelMLP).  The CorrelationNet
uses this latent tensor to learn spatially-varying α, β correction factors.

Why subclass rather than compose?
  - All FNO internals (lifting, fno_blocks, projection) are PyTorch
    ``nn.Module`` attributes and are therefore directly accessible on
    ``self``.  No private API abuse is needed.
  - ``freeze_lf()`` / ``unfreeze_lf()`` are called on the *parent*
    ``MF_FNO`` model and operate on ``self.lf_branch.parameters()`` – this
    works transparently because subclassing preserves the parameter tree.

NeuralOperator FNO kwargs used
-------------------------------
    n_modes              = lf_n_modes    (e.g. (24,) for 1-D)
    in_channels          = in_channels   (6 feature channels)
    out_channels         = hidden_channels  ← NOT 1!
                           We project to hidden space first, then use a
                           separate projection head so the hidden tensor
                           stays available.  Alternatively we keep
                           out_channels=1 and tap hidden before projection;
                           we choose the latter to keep the FNO footprint
                           as close to stock as possible.
    hidden_channels      = lf_hidden
    n_layers             = lf_n_layers
    positional_embedding = None   (x/c already in channel 0)
    factorization        = lf_factorization  (None for full-rank)
    rank                 = lf_rank
    channel_mlp_dropout  = dropout_p   (→ MC-Dropout UQ)
    norm                 = "instance_norm"

Implementation note on hidden extraction
-----------------------------------------
``FNO.forward()`` runs:
    1. positional_embedding(x)   [skipped, set to None]
    2. lifting(x)               → (B, hidden_channels, L)
    3. fno_blocks(x, layer_idx) for each layer
    4. domain_padding unpad     [skipped, set to None]
    5. projection(x)            → (B, out_channels, L)

We replicate steps 1-4 manually in ``forward_with_hidden()`` to capture
the tensor between steps 4 and 5, then call ``self.projection()`` ourselves.
This is a minimal override that adds zero new parameters.
"""

import torch
import torch.nn as nn

from neuralop.models import FNO


class LF_FNO(FNO):
    """
    Low-Fidelity FNO branch.

    Inherits everything from ``neuralop.models.FNO``.
    Adds ``forward_with_hidden()`` to expose the pre-projection latent state.

    Parameters
    ----------
    in_channels  : feature channels going into the FNO (default 6)
    hidden       : latent channel width
    n_modes      : Fourier modes per dimension, e.g. (24,) for 1-D
    n_layers     : number of FNO spectral-conv blocks
    dropout_p    : channel-MLP dropout (also used for MC-Dropout UQ)
    factorization: weight factorisation, None for full-rank FNO
    rank         : factorisation rank (ignored when factorization=None)
    """

    def __init__(self,
                 in_channels:   int   = 6,
                 hidden:        int   = 64,
                 n_modes:       tuple = (24,),
                 n_layers:      int   = 4,
                 dropout_p:     float = 0.10,
                 factorization: str   = None,
                 rank:          float = 1.0):

        super().__init__(
            n_modes              = n_modes,
            in_channels          = in_channels,
            out_channels         = 1,          # scalar Cp
            hidden_channels      = hidden,
            n_layers             = n_layers,
            positional_embedding = None,       # x/c already in channel 0
            norm                 = "instance_norm",
            use_channel_mlp      = True,
            channel_mlp_dropout  = dropout_p,
            factorization        = factorization,
            rank                 = rank,
        )

    # ------------------------------------------------------------------
    # Standard FNO forward (returns Cp prediction only)
    # Inherited from FNO – no override needed.
    # ------------------------------------------------------------------

    def forward_with_hidden(self, x: torch.Tensor):
        """
        Full forward pass that also returns the pre-projection latent tensor.

        Replicates FNO.forward() step-by-step, capturing the hidden state
        after ``fno_blocks`` but before ``projection``.

        Parameters
        ----------
        x : (B, in_channels, L)

        Returns
        -------
        u_lf   : (B, 1, L)              normalised Cp prediction
        hidden : (B, hidden_channels, L) pre-projection latent tensor
        """
        # Step 1: positional embedding – skipped (set to None in __init__)
        # Step 2: lifting  (in_channels → hidden_channels)
        h = self.lifting(x)

        # Step 3: domain padding – skipped (None)
        # Step 4: FNO spectral-conv blocks
        output_shape = [None] * self.n_layers
        for layer_idx in range(self.n_layers):
            h = self.fno_blocks(h, layer_idx,
                                output_shape=output_shape[layer_idx])

        # Capture hidden state before projection
        hidden = h                          # (B, hidden_channels, L)

        # Step 5: projection  (hidden_channels → 1)
        u_lf = self.projection(h)           # (B, 1, L)

        return u_lf, hidden
