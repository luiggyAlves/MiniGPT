"""Treina o tokenizador BPE (implementação própria) numa amostra da Wikipédia PT.

Exemplo:
    python scripts/train_tokenizer.py --vocab_size 32000 --num_docs 100000 \
        --out tokenizer/tokenizer.json
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigpt.data import WIKI_CONFIG, WIKI_DATASET, iter_documents  # noqa: E402
from minigpt.tokenizer import BPETokenizer, Tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vocab_size", type=int, default=32_000)
    ap.add_argument("--num_docs", type=int, default=100_000, help="documentos amostrados para treinar")
    ap.add_argument("--min_frequency", type=int, default=2)
    ap.add_argument("--dataset", default=WIKI_DATASET)
    ap.add_argument("--config", default=WIKI_CONFIG)
    ap.add_argument("--text_file", default=None, help="usar um .txt local em vez do dataset")
    ap.add_argument("--num_workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="tokenizer/tokenizer.json")
    args = ap.parse_args()

    t0 = time.time()
    docs = list(
        iter_documents(
            args.dataset, args.config, args.text_file,
            shuffle_seed=args.seed, num_docs=args.num_docs,
        )
    )
    n_chars = sum(len(d) for d in docs)
    print(f"{len(docs):,} documentos, {n_chars / 1e6:.1f}M caracteres ({time.time() - t0:.0f}s)")

    t0 = time.time()
    tok = BPETokenizer.train(
        docs, args.vocab_size, min_frequency=args.min_frequency,
        num_workers=args.num_workers, verbose=True,
    )
    print(f"treino do BPE: {time.time() - t0:.0f}s | vocab={tok.vocab_size}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(out)
    print(f"salvo em {out}")

    # Verifica que o motor rápido (Rust) reproduz a codificação de referência
    fast = Tokenizer(out)
    sample = random.Random(0).sample(docs, min(200, len(docs)))
    mismatches = sum(tok.encode(d[:2000]) != fast.encode(d[:2000]) for d in sample)
    roundtrip = all(fast.decode(fast.encode(d)) == d for d in sample)
    n_tok = sum(len(fast.encode(d)) for d in sample)
    print(
        f"verificação: {mismatches} divergências em {len(sample)} docs | "
        f"round-trip ok: {roundtrip} | "
        f"{sum(len(d) for d in sample) / n_tok:.2f} caracteres/token"
    )
    if mismatches or not roundtrip:
        sys.exit("ERRO: codificação inconsistente")
    print("exemplo:", [fast.decode([i]) for i in fast.encode("A inteligência artificial no Brasil")])


if __name__ == "__main__":
    main()
