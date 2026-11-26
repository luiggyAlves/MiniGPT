"""Transformer decoder-only (estilo GPT) implementado do zero em PyTorch.

Componentes:
  * embeddings de token + embeddings posicionais aprendidos
  * blocos pré-LayerNorm com atenção multicabeça causal e MLP (GELU)
  * pesos compartilhados entre embedding de entrada e cabeça de saída
  * KV-cache para geração autoregressiva eficiente
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig

KVCache = tuple[torch.Tensor, torch.Tensor]


class LayerNorm(nn.Module):
    """LayerNorm com bias opcional (o nn.LayerNorm antigo não permite bias=False)."""

    def __init__(self, ndim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.dropout = cfg.dropout
        # Q, K e V projetados de uma vez só (uma matmul em vez de três)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.RESIDUAL_SCALE = True  # type: ignore[attr-defined]
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, kv_cache: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, nh, T, hd)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        # scaled_dot_product_attention usa FlashAttention / memory-efficient
        # attention quando disponível na GPU.
        if kv_cache is None or T > 1:
            if kv_cache is None:
                y = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True,
                    dropout_p=self.dropout if self.training else 0.0,
                )
            else:
                # prefill com cache prévio: query i enxerga até a posição past+i
                past = k.size(2) - T
                mask = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device)
                mask = torch.tril(mask, diagonal=past)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            # um único token novo: ele pode olhar todas as posições do cache
            y = F.scaled_dot_product_attention(q, k, v)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y)), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.RESIDUAL_SCALE = True  # type: ignore[attr-defined]
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(
        self, x: torch.Tensor, kv_cache: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        a, new_cache = self.attn(self.ln1(x), kv_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # embeddings de token
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # embeddings posicionais
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.grad_checkpointing = False

        self.apply(self._init_weights)
        # Inicialização escalonada das projeções residuais (GPT-2)
        std_resid = 0.02 / math.sqrt(2 * cfg.n_layer)
        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "RESIDUAL_SCALE", False):
                nn.init.normal_(m.weight, mean=0.0, std=std_resid)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wpe.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache] | None]:
        """Retorna (logits, loss, novos_kv_caches).

        No treino (targets != None) os logits de todas as posições são calculados.
        Na inferência sem targets, apenas o logit da última posição é calculado.
        """
        B, T = idx.shape
        past = 0 if kv_caches is None else kv_caches[0][0].size(2)
        if past + T > self.cfg.block_size:
            raise ValueError(
                f"sequência de {past + T} tokens excede block_size={self.cfg.block_size}"
            )
        pos = torch.arange(past, past + T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))

        use_cache = kv_caches is not None or (targets is None and not self.training)
        new_caches: list[KVCache] = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            if self.grad_checkpointing and self.training:
                x, c = checkpoint(block, x, cache, use_reentrant=False)
            else:
                x, c = block(x, cache)
            if use_cache:
                new_caches.append(c)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-1,
            )
            return logits, loss, None
        logits = self.lm_head(x[:, [-1], :])
        return logits, None, (new_caches if use_cache else None)

    def configure_optimizer(
        self, weight_decay: float, lr: float, betas: tuple[float, float], device_type: str
    ) -> torch.optim.Optimizer:
        # weight decay só em matrizes (pesos 2D); bias e LayerNorm ficam sem decay
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = device_type == "cuda"
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        repetition_penalty: float = 1.0,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Geração autoregressiva com KV-cache, top-k, top-p e penalidade de repetição."""
        was_training = self.training
        self.eval()
        caches: list[KVCache] | None = None
        inp = idx[:, -self.cfg.block_size :]
        for _ in range(max_new_tokens):
            if caches is not None and caches[0][0].size(2) >= self.cfg.block_size:
                # contexto cheio: recomeça o cache com a janela mais recente
                caches = None
                inp = idx[:, -(self.cfg.block_size - 1) :]
            logits, _, caches = self(inp, kv_caches=caches)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                prev = torch.gather(logits, 1, idx)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits.scatter_(1, idx, prev)

            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    cum = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                    remove = cum - torch.softmax(sorted_logits, dim=-1) > top_p
                    sorted_logits[remove] = -float("inf")
                    logits = torch.full_like(logits, -float("inf")).scatter(
                        1, sorted_idx, sorted_logits
                    )
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
            inp = next_id
            if eos_id is not None and bool((next_id == eos_id).all()):
                break
        self.train(was_training)
        return idx
