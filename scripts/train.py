"""Pré-treino do MiniGPT.

Otimizações para o Colab:
  * precisão mista automática (bf16 em A100/L4, fp16 + GradScaler na T4)
  * torch.compile + FlashAttention (scaled_dot_product_attention) + AdamW fused
  * acumulação de gradiente: batch efetivo de ~0.5M tokens em qualquer GPU
  * checkpoints periódicos (ex.: no Google Drive) e retomada automática
  * limite de tempo (--max_runtime_min) para salvar antes da sessão cair

Exemplo:
    python scripts/train.py --data_dir data --out_dir /content/drive/MyDrive/minigpt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigpt.config import PRESETS, ModelConfig, TrainConfig  # noqa: E402
from minigpt.data import TokenLoader, read_meta  # noqa: E402
from minigpt.model import GPT  # noqa: E402
from minigpt.utils import (  # noqa: E402
    auto_micro_batch,
    compile_supported,
    detect_hardware,
    flops_per_token,
    fmt_time,
)


def parse_args() -> tuple[TrainConfig, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    for f in dataclasses.fields(TrainConfig):
        if f.name == "model":
            continue
        val = getattr(defaults, f.name)
        if isinstance(val, bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes", "sim"), default=val)
        else:
            ap.add_argument(f"--{f.name}", type=type(val), default=val)
    ap.add_argument("--block_size", type=int, default=0, help="sobrescreve o contexto do preset")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--max_runtime_min", type=float, default=0, help="salva e sai após N minutos (0 = sem limite)")
    ap.add_argument("--no_resume", action="store_true", help="ignora checkpoint existente")
    args = ap.parse_args()
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig) if f.name != "model"})
    return cfg, args


def lr_at(step: int, cfg: TrainConfig, max_steps: int) -> float:
    """Warmup linear seguido de decaimento cosseno até min_lr."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= max_steps:
        return cfg.min_lr
    ratio = (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (cfg.lr - cfg.min_lr)


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    cfg, args = parse_args()
    hw = detect_hardware(cfg.dtype)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    meta = read_meta(cfg.data_dir)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt_last.pt"

    # ------------------------------------------------------------- modelo
    resume = ckpt_path.exists() and not args.no_resume
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False) if resume else None
    if ckpt is not None:
        mcfg = ModelConfig.from_dict(ckpt["model_config"])
        print(f"retomando de {ckpt_path} (passo {ckpt['step']})")
    else:
        preset = dict(PRESETS[cfg.preset])
        if args.block_size:
            preset["block_size"] = args.block_size
        mcfg = ModelConfig(vocab_size=meta["vocab_size"], dropout=args.dropout, **preset)
    cfg.model = mcfg

    model = GPT(mcfg)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    model.grad_checkpointing = cfg.grad_checkpointing
    model.to(hw.device)
    n_params = model.num_params()

    # --------------------------------------------------------------- batch
    if cfg.micro_batch_size <= 0:
        cfg.micro_batch_size = auto_micro_batch(hw, mcfg.n_embd, mcfg.block_size)
    tokens_per_micro = cfg.micro_batch_size * mcfg.block_size
    grad_accum = max(1, round(cfg.tokens_per_step / tokens_per_micro))
    tokens_per_step = grad_accum * tokens_per_micro
    budget = min(cfg.total_tokens, meta["train_tokens"]) if cfg.total_tokens else meta["train_tokens"]
    max_steps = max(1, budget // tokens_per_step)

    print(f"GPU/dispositivo: {hw.name} ({hw.mem_gb:.0f} GB) | dtype: {hw.dtype}")
    print(f"modelo: {n_params / 1e6:.1f}M parâmetros | {json.dumps(dataclasses.asdict(mcfg))}")
    print(
        f"batch: {cfg.micro_batch_size} seq x {mcfg.block_size} tok x {grad_accum} acum = "
        f"{tokens_per_step:,} tokens/passo | {max_steps:,} passos = {max_steps * tokens_per_step / 1e6:.0f}M tokens"
    )

    train_loader = TokenLoader(
        Path(cfg.data_dir) / "train.bin", mcfg.block_size, cfg.micro_batch_size, hw.device, seed=cfg.seed
    )
    val_loader = TokenLoader(
        Path(cfg.data_dir) / "val.bin", mcfg.block_size, cfg.micro_batch_size, hw.device, seed=cfg.seed
    )

    # ---------------------------------------------------------- otimizador
    optimizer = model.configure_optimizer(cfg.weight_decay, cfg.lr, (cfg.beta1, cfg.beta2), hw.device_type)
    scaler = torch.amp.GradScaler("cuda", enabled=(hw.dtype == torch.float16))
    step = 0
    best_val = float("inf")
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        best_val = ckpt.get("best_val", best_val)
        train_loader.cursor = ckpt["data_cursor"]
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"])
        del ckpt

    raw_model = model
    if cfg.compile and compile_supported(hw):
        print("compilando o modelo com torch.compile (leva ~1-2 min)...")
        model = torch.compile(model)

    cfg.save(out / "train_config.json")
    log_file = open(out / "log.jsonl", "a")
    wandb = None
    if cfg.wandb_project:
        import wandb as _wandb

        wandb = _wandb
        wandb.init(project=cfg.wandb_project, config=cfg.to_dict(), resume="allow", id=out.name)

    def save_checkpoint() -> None:
        atomic_save(
            {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "model_config": dataclasses.asdict(mcfg),
                "train_config": cfg.to_dict(),
                "step": step,
                "data_cursor": train_loader.cursor,
                "best_val": best_val,
                "torch_rng": torch.get_rng_state(),
                "meta": meta,
            },
            ckpt_path,
        )

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        rng = np.random.default_rng(0)  # mesmos batches a cada avaliação
        losses = []
        for _ in range(cfg.eval_iters):
            x, y = val_loader.random_batch(rng)
            with hw.autocast():
                _, loss, _ = model(x, y)
            losses.append(loss.item())
        model.train()
        return float(np.mean(losses))

    # Interrupções (Ctrl+C, botão "parar" do Colab) salvam o checkpoint antes de sair
    stop = {"flag": False}

    def _handler(signum, frame):  # noqa: ANN001
        stop["flag"] = True
        print("\ninterrupção recebida: salvando checkpoint no fim do passo atual...")

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)

    fpt = flops_per_token(n_params, mcfg.n_layer, mcfg.n_embd, mcfg.block_size)
    t_start = time.time()
    t_last = time.time()
    tokens_since = 0
    model.train()
    x, y = train_loader.next_batch()

    while step < max_steps:
        if step % cfg.eval_interval == 0 and step > 0:
            val = evaluate()
            improved = val < best_val
            best_val = min(best_val, val)
            print(f"[aval] passo {step} | val loss {val:.4f} | perplexidade {math.exp(val):.2f}")
            log_file.write(json.dumps({"step": step, "val_loss": val, "val_ppl": math.exp(val)}) + "\n")
            log_file.flush()
            if wandb:
                wandb.log({"val/loss": val, "val/ppl": math.exp(val)}, step=step)
            if improved:
                atomic_save({"model": raw_model.state_dict(), "model_config": dataclasses.asdict(mcfg),
                             "step": step, "val_loss": val, "meta": meta}, out / "model_best.pt")

        lr = lr_at(step, cfg, max_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_accum = 0.0
        for _ in range(grad_accum):
            with hw.autocast():
                _, loss, _ = model(x, y)
                loss = loss / grad_accum
            x, y = train_loader.next_batch()  # pré-carrega o próximo batch enquanto a GPU calcula
            scaler.scale(loss).backward()
            loss_accum += loss.detach()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_since += tokens_per_step

        if step % cfg.log_interval == 0 or step == max_steps:
            loss_val = float(loss_accum)  # sincroniza com a GPU só aqui
            dt = time.time() - t_last
            tps = tokens_since / dt
            mfu = f" | MFU {100 * fpt * tps / hw.peak_flops:.1f}%" if hw.peak_flops else ""
            eta = (max_steps - step) * tokens_per_step / tps
            print(
                f"passo {step}/{max_steps} | loss {loss_val:.4f} | lr {lr:.2e} | "
                f"norma grad {float(grad_norm):.2f} | {tps / 1e3:.1f}k tok/s{mfu} | ETA {fmt_time(eta)}",
                flush=True,
            )
            log_file.write(json.dumps({"step": step, "loss": loss_val, "lr": lr, "tok_s": tps}) + "\n")
            log_file.flush()
            if wandb:
                wandb.log({"train/loss": loss_val, "lr": lr, "tok_s": tps}, step=step)
            t_last = time.time()
            tokens_since = 0

        timeout = args.max_runtime_min and (time.time() - t_start) / 60 >= args.max_runtime_min
        if step % cfg.ckpt_interval == 0 or stop["flag"] or timeout:
            # o batch já pré-carregado não foi usado: devolve-o ao loader
            train_loader.cursor -= cfg.micro_batch_size
            save_checkpoint()
            train_loader.cursor += cfg.micro_batch_size
            print(f"checkpoint salvo (passo {step})")
        if stop["flag"] or timeout:
            print("treino pausado; rode o mesmo comando para continuar.")
            break

    if step >= max_steps:
        val = evaluate()
        print(f"treino concluído | val loss {val:.4f} | perplexidade {math.exp(val):.2f}")
        log_file.write(json.dumps({"step": step, "val_loss": val, "val_ppl": math.exp(val)}) + "\n")
        train_loader.cursor -= cfg.micro_batch_size
        save_checkpoint()
        atomic_save({"model": raw_model.state_dict(), "model_config": dataclasses.asdict(mcfg),
                     "step": step, "val_loss": val, "meta": meta}, out / "model_final.pt")
    log_file.close()


if __name__ == "__main__":
    main()
