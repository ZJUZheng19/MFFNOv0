"""
models/__init__.py
------------------
Public API for the MF-FNO model package.

All four classes are built on NeuralOperator primitives:

    LF_FNO          subclasses  neuralop.models.FNO
    HF_FNO          subclasses  neuralop.models.TFNO
    CorrelationNet  composes    neuralop.layers.FNOBlocks
                              + neuralop.layers.ChannelMLP
    MF_FNO          assembles   the three branches above
"""

from .lf_fno        import LF_FNO
from .correlation_net import CorrelationNet
from .hf_fno        import HF_FNO
from .mf_fno        import MF_FNO

__all__ = ["LF_FNO", "CorrelationNet", "HF_FNO", "MF_FNO"]
