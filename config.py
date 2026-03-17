"""
config.py
---------
Centralised configuration for the NeuralOperator-based MF-FNO experiment.

NeuralOperator parameter mapping
---------------------------------
FNO / TFNO constructor kwargs:

    n_modes              : Tuple[int]  – Fourier modes kept per dimension
                           For 1-D airfoil surface: (n_modes,)
    in_channels          : number of input feature channels
    out_channels         : number of output channels (1 = scalar Cp)
    hidden_channels      : latent width
    n_layers             : number of FNO spectral-conv blocks
    positional_embedding : None  (x/c already encoded as a channel)
    factorization        : "Tucker" for TFNO; None for full FNO
    rank                 : Tucker rank fraction (0.1 → ~10 % of FNO params)
    channel_mlp_dropout  : dropout in channel-mixing MLP (→ MC-Dropout UQ)
    norm                 : "instance_norm" for per-sample normalisation

FNOBlocks (used directly in CorrelationNet):
    in_channels, out_channels, n_modes, n_layers, use_channel_mlp, norm
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class PathConfig:
    lf_root:  str = "xfoil_dataset"
    hf_root:  str = "adflow_dataset"
    save_dir: str = "checkpoints"
    plot_dir: str = "plots"
    log_file: str = "train.log"


@dataclass
class DataConfig:
    n_points:    int   = 200
    normalise:   bool  = True
    val_frac_hf: float = 0.2
    seed:        int   = 42


@dataclass
class ModelConfig:
    in_channels:  int = 6    # [x/c, y/c, κ, AoA*, Ma, Re*]
    out_channels: int = 1    # Cp

    # LF branch – full-rank FNO (many samples, no over-fit risk)
    lf_n_modes:       Tuple[int, ...] = (24,)
    lf_hidden:        int             = 64
    lf_n_layers:      int             = 4
    lf_factorization: Optional[str]   = None
    lf_rank:          float           = 1.0

    # Correlation network – FNOBlocks from neuralop.layers
    corr_n_modes:  Tuple[int, ...] = (16,)
    corr_n_layers: int             = 2

    # HF residual branch – TFNO (Tucker, rank=0.1 → sparse regularisation)
    hf_n_modes:       Tuple[int, ...] = (24,)
    hf_hidden:        int             = 64
    hf_n_layers:      int             = 4
    hf_factorization: str             = "Tucker"
    hf_rank:          float           = 0.1

    # MC-Dropout probability (maps to channel_mlp_dropout in FNO kwargs)
    dropout_p: float = 0.10


@dataclass
class TrainConfig:
    stage1_epochs: int   = 200;  stage1_lr: float = 1e-3
    stage1_batch:  int   = 32;   stage1_wd: float = 1e-4

    stage2_epochs: int   = 300;  stage2_lr: float = 5e-4
    stage2_batch:  int   = 8;    stage2_wd: float = 1e-4

    stage3_epochs: int   = 100;  stage3_lr: float = 1e-4
    stage3_batch:  int   = 8;    stage3_wd: float = 1e-4

    use_scheduler: bool  = True
    eta_min:       float = 1e-6


@dataclass
class LossConfig:
    lam_lf:     float = 0.10
    lam_cl:     float = 0.10
    lam_kutta:  float = 0.05
    lam_smooth: float = 0.01


@dataclass
class EvalConfig:
    mc_samples: int = 30
    n_plot:     int = 4


@dataclass
class Config:
    paths: PathConfig  = field(default_factory=PathConfig)
    data:  DataConfig  = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss:  LossConfig  = field(default_factory=LossConfig)
    eval:  EvalConfig  = field(default_factory=EvalConfig)


cfg = Config()
