"""Detecção de hardware e utilitários de desempenho (pensados para o Colab)."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch

# Pico teórico (dense, sem esparsidade) em bf16/fp16, para estimar MFU.
_PEAK_FLOPS = {
    "H100": 989e12,
    "A100": 312e12,
    "L4": 121e12,
    "A10": 125e12,
    "V100": 125e12,
    "T4": 65e12,
}


@dataclass
class Hardware:
    device: str
    device_type: str
    dtype: torch.dtype
    name: str
    mem_gb: float
    peak_flops: float | None

    def autocast(self):
        if self.device_type == "cuda" and self.dtype != torch.float32:
            return torch.autocast(device_type="cuda", dtype=self.dtype)
        return nullcontext()


def detect_hardware(dtype: str = "auto") -> Hardware:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        mem_gb = props.total_memory / 1024**3
        # bf16 nativo só a partir da arquitetura Ampere (compute capability 8.x).
        # A T4 (7.5) do Colab gratuito usa fp16 + GradScaler.
        bf16_ok = props.major >= 8
        if dtype == "auto":
            dt = torch.bfloat16 if bf16_ok else torch.float16
        else:
            dt = getattr(torch, dtype)
        peak = next((v for k, v in _PEAK_FLOPS.items() if k in name), None)
        # TF32 acelera as matmuls que ficam em fp32 nas GPUs Ampere+
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return Hardware("cuda", "cuda", dt, name, mem_gb, peak)
    if torch.backends.mps.is_available():
        return Hardware("mps", "mps", torch.float32, "Apple MPS", 0.0, None)
    return Hardware("cpu", "cpu", torch.float32, f"CPU ({os.cpu_count()} núcleos)", 0.0, None)


def auto_micro_batch(hw: Hardware, n_embd: int, block_size: int) -> int:
    """Micro-batch conservador para o modelo base (768/1024) conforme a VRAM."""
    if hw.device_type != "cuda":
        return 4
    scale = (768 * 1024) / (n_embd * block_size)
    if hw.mem_gb >= 70:
        base = 48
    elif hw.mem_gb >= 38:
        base = 24
    elif hw.mem_gb >= 22:
        base = 12
    else:
        base = 8
    return max(1, int(base * scale))


def flops_per_token(n_params: int, n_layer: int, n_embd: int, block_size: int) -> float:
    """FLOPs de treino por token (forward+backward), conforme o paper do PaLM."""
    return 6 * n_params + 12 * n_layer * n_embd * block_size


def compile_supported(hw: Hardware) -> bool:
    if hw.device_type != "cuda" or not hasattr(torch, "compile"):
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 7  # Triton exige compute capability >= 7.0


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
