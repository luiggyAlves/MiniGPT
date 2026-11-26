"""Tokeniza a Wikipédia PT e grava os tokens em train.bin / val.bin (uint16).

Cada documento termina com o token <|endoftext|>. ~0.5% dos documentos vão
para validação. O orçamento padrão é de 800M tokens de treino.

Exemplo:
    python scripts/prepare_data.py --tokenizer tokenizer/tokenizer.json --out_dir data
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigpt.data import WIKI_CONFIG, WIKI_DATASET, iter_documents  # noqa: E402
from minigpt.tokenizer import Tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--max_train_tokens", type=int, default=800_000_000)
    ap.add_argument("--val_every", type=int, default=200, help="1 em cada N documentos vai para validação")
    ap.add_argument("--batch_docs", type=int, default=2048)
    ap.add_argument("--dataset", default=WIKI_DATASET)
    ap.add_argument("--config", default=WIKI_CONFIG)
    ap.add_argument("--text_file", default=None)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    tok = Tokenizer(args.tokenizer)
    assert tok.vocab_size <= 65_535, "uint16 exige vocabulário < 65536"
    eot = tok.eot_id

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f_train = open(out / "train.bin", "wb")
    f_val = open(out / "val.bin", "wb")
    n_train = n_val = n_docs = 0
    t0 = time.time()

    def flush(batch: list[str], is_val: list[bool]) -> None:
        nonlocal n_train, n_val
        tr: list[int] = []
        va: list[int] = []
        for ids, v in zip(tok.encode_batch(batch), is_val):
            ids.append(eot)
            (va if v else tr).extend(ids)
        if tr:
            np.asarray(tr, dtype=np.uint16).tofile(f_train)
            n_train += len(tr)
        if va:
            np.asarray(va, dtype=np.uint16).tofile(f_val)
            n_val += len(va)

    batch: list[str] = []
    flags: list[bool] = []
    docs = iter_documents(args.dataset, args.config, args.text_file, shuffle_seed=args.seed)
    for doc in docs:
        batch.append(doc)
        flags.append(n_docs % args.val_every == 0)
        n_docs += 1
        if len(batch) >= args.batch_docs:
            flush(batch, flags)
            batch, flags = [], []
            el = time.time() - t0
            print(
                f"\r{n_docs:,} docs | treino {n_train / 1e6:.1f}M tokens | "
                f"val {n_val / 1e6:.2f}M | {n_train / el / 1e6:.2f}M tok/s",
                end="", flush=True,
            )
            if args.max_train_tokens and n_train >= args.max_train_tokens:
                break
    if batch:
        flush(batch, flags)
    f_train.close()
    f_val.close()

    # corta exatamente no orçamento de tokens
    if args.max_train_tokens and n_train > args.max_train_tokens:
        with open(out / "train.bin", "r+b") as f:
            f.truncate(args.max_train_tokens * 2)
        n_train = args.max_train_tokens

    meta = {
        "vocab_size": tok.vocab_size,
        "eot_id": eot,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "documents": n_docs,
        "tokenizer": str(Path(args.tokenizer).resolve()),
        "dataset": args.text_file or f"{args.dataset}/{args.config}",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nconcluído em {time.time() - t0:.0f}s: {json.dumps(meta, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
