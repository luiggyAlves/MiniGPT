"""Configurações do modelo e do treinamento."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 32_000
    block_size: int = 1024  # tamanho máximo do contexto
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False  # sem bias nas Linear/LayerNorm: um pouco mais rápido e estável

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd precisa ser divisível por n_head")

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# Presets. O "base" (~110M parâmetros com vocab de 32k, embeddings compartilhados)
# é o modelo do projeto; os menores servem para testes rápidos ou GPUs fracas.
PRESETS: dict[str, dict] = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=256, block_size=256),
    "small": dict(n_layer=8, n_head=8, n_embd=512, block_size=512),
    "base": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024),
}


@dataclass
class TrainConfig:
    # dados / saída
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    # modelo
    preset: str = "base"
    model: ModelConfig = field(default_factory=ModelConfig)
    # otimização
    total_tokens: int = 800_000_000  # orçamento de tokens do pré-treino
    tokens_per_step: int = 524_288  # ~0.5M tokens por passo (batch efetivo)
    micro_batch_size: int = 0  # sequências por micro-batch (0 = automático pela VRAM)
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100  # ~7% dos ~1500 passos
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # sistema
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    compile: bool = True
    grad_checkpointing: bool = False
    seed: int = 1337
    # avaliação / logs / checkpoints
    eval_interval: int = 100
    eval_iters: int = 50
    log_interval: int = 5
    ckpt_interval: int = 100
    wandb_project: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
