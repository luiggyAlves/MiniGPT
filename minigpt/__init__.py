"""MiniGPT: modelo de linguagem decoder-only treinado do zero em português."""

from .config import PRESETS, ModelConfig, TrainConfig
from .model import GPT

__all__ = ["GPT", "ModelConfig", "TrainConfig", "PRESETS"]
__version__ = "0.1.0"
