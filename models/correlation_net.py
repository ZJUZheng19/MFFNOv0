"""
models/correlation_net.py
--------------------------
Cross-fidelity correlation network built from NeuralOperator layer primitives.

Purpose
-------
Learns the spatially-varying linear mapping between LF and HF Cp:

    u_HF_approx(x) ≈  α(x) · u_LF(x)  +  β(x)

where α and β are *functions of the surface coordinate*, not scalars.
This is the "linear branch" of Meng & Karniadakis (2020), extended from
a global scalar to a spatially-resolved function via operator layers.

Components from ``neuralop.layers``
-------------------------------------
``FNOBlocks``
    Provides the spectral-conv + skip + ChannelMLP stack without the
    lifting/projection wrappers present in ``FNO``.  Used here as the
    main feature extractor that mixes the LF prediction with the LF
    latent representation.

    Constructor: FNOBlocks(in_channels, out_channels, n_modes,
                           n_layers, use_channel_mlp, norm, ...)

    Forward:     h = fno_blocks(h, layer_idx)  – called in a loop

``ChannelMLP``
    Pointwise MLP (1-D conv with non-linearity).  Used for:
      (a) the input projection  (lf_hidden + 1 → corr_width)
      (b) the output head       (corr_width → 2 channels: α_raw, β)

    Constructor: ChannelMLP(in_channels, out_channels,
                            hidden_channels, n_layers, n_dim)

Architecture
------------
    Input:
        u_lf   : (B, 1, L)           LF Cp prediction
        hidden : (B, lf_hidden, L)   LF latent representation

    [concat] → (B, lf_hidden+1, L)

    ChannelMLP(lf_hidden+1 → corr_width)         [input projection]

    FNOBlocks × corr_n_layers

    ChannelMLP(corr_width → 2)                   [output head]

    split → α_raw (B,1,L)  and  β (B,1,L)
    α = 1 + 0.5·tanh(α_raw)   ∈ (0.5, 1.5)  [initialised near identity]
    β = β                      free offset

Activation constraint on α
----------------------------
Constraining α ∈ (0.5, 1.5) initialises the mapping near the identity
(α=1, β=0), making the network start from a physically sensible point:
the HF field ≈ LF field plus a small correction.  This dramatically
stabilises Stage-2 training when the HF dataset is tiny.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralop.layers.fno_block  import FNOBlocks
from neuralop.layers.channel_mlp import ChannelMLP


class CorrelationNet(nn.Module):
    """
    Cross-fidelity linear correlation module.

    Parameters
    ----------
    lf_hidden    : channel width of the LF latent representation
    n_modes      : Fourier modes for FNOBlocks, e.g. (16,) for 1-D
    n_layers     : number of FNOBlock iterations
    dropout_p    : channel-MLP dropout
    """

    def __init__(self,
                 lf_hidden:  int   = 64,
                 n_modes:    tuple = (16,),
                 n_layers:   int   = 2,
                 dropout_p:  float = 0.10):
        super().__init__()

        in_ch      = lf_hidden + 1          # hidden channels  +  u_lf scalar
        corr_width = lf_hidden              # keep same width as LF branch

        # (a) Input projection: map concatenated input to corr_width
        self.input_proj = ChannelMLP(
            in_channels     = in_ch,
            out_channels    = corr_width,
            hidden_channels = corr_width,
            n_layers        = 2,
            n_dim           = 1,            # 1-D surface
            non_linearity   = F.gelu,
        )

        # (b) FNOBlocks: mix spatial features in the frequency domain
        #     Note: FNOBlocks.forward(x, layer_idx) must be called in a loop
        self.fno_blocks = FNOBlocks(
            in_channels     = corr_width,
            out_channels    = corr_width,
            n_modes         = n_modes,
            n_layers        = n_layers,
            use_channel_mlp = True,
            channel_mlp_dropout = dropout_p,
            norm            = "instance_norm",
            fno_skip        = "linear",
        )
        self.n_layers = n_layers

        # (c) Output head: project to 2 channels (α_raw, β)
        self.output_head = ChannelMLP(
            in_channels     = corr_width,
            out_channels    = 2,
            hidden_channels = corr_width // 2,
            n_layers        = 2,
            n_dim           = 1,
            non_linearity   = F.gelu,
        )

    # ------------------------------------------------------------------

    def forward(self,
                u_lf:   torch.Tensor,
                hidden: torch.Tensor):
        """
        Parameters
        ----------
        u_lf   : (B, 1, L)
        hidden : (B, lf_hidden, L)

        Returns
        -------
        alpha : (B, 1, L)  scale factor,  constrained to (0.5, 1.5)
        beta  : (B, 1, L)  additive offset, unconstrained
        """
        # Concatenate LF prediction with LF latent representation
        h = torch.cat([hidden, u_lf], dim=1)     # (B, lf_hidden+1, L)

        # Input projection
        h = self.input_proj(h)                   # (B, corr_width, L)

        # FNO spectral-conv blocks (called per layer as NeuralOperator API)
        for layer_idx in range(self.n_layers):
            h = self.fno_blocks(h, layer_idx)    # (B, corr_width, L)

        # Output head
        out = self.output_head(h)                # (B, 2, L)

        alpha_raw = out[:, 0:1, :]               # (B, 1, L)
        beta      = out[:, 1:2, :]               # (B, 1, L)

        # Soft-constrain α ∈ (0.5, 1.5) for training stability
        alpha = 1.0 + 0.5 * torch.tanh(alpha_raw)

        return alpha, beta
