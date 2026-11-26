"""Gera texto com um checkpoint treinado.

Exemplos:
    python scripts/generate.py --ckpt checkpoints/model_best.pt --prompt "O Brasil é"
    python scripts/generate.py --ckpt checkpoints/model_best.pt --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigpt.config import ModelConfig  # noqa: E402
from minigpt.model import GPT  # noqa: E402
from minigpt.tokenizer import Tokenizer  # noqa: E402
from minigpt.utils import detect_hardware  # noqa: E402


def load_model(ckpt_path: str, device: str) -> GPT:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig.from_dict(ckpt["model_config"]))
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--prompt", default="O Brasil é")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    hw = detect_hardware()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = Tokenizer(args.tokenizer)
    model = load_model(args.ckpt, hw.device)
    print(f"modelo carregado: {model.num_params() / 1e6:.1f}M parâmetros em {hw.name}\n")

    def run(prompt: str) -> None:
        ids = tok.encode(prompt) or [tok.eot_id]
        x = torch.tensor([ids] * args.num_samples, device=hw.device)
        t0 = time.time()
        with hw.autocast():
            out = model.generate(
                x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                top_p=args.top_p, repetition_penalty=args.repetition_penalty, eos_id=tok.eot_id,
            )
        dt = time.time() - t0
        for row in out.tolist():
            text = tok.decode(row).split("<|endoftext|>")[0]
            print(text)
            print("-" * 80)
        n_new = out.size(1) - x.size(1)
        print(f"({n_new * args.num_samples / dt:.0f} tokens/s)\n")

    if args.interactive:
        print("Digite um prompt (linha vazia ou Ctrl+D para sair).")
        while True:
            try:
                prompt = input(">>> ").strip()
            except EOFError:
                break
            if not prompt:
                break
            run(prompt)
    else:
        run(args.prompt)


if __name__ == "__main__":
    main()
