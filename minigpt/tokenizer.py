"""Tokenizador BPE em nível de bytes, implementado do zero.

O *treinamento* (aprendizado das fusões) e um codificador de referência são
escritos em Python puro neste arquivo. Depois de treinado, o vocabulário e as
fusões são exportados no formato ``tokenizer.json`` da biblioteca
``tokenizers`` (Rust), que aplica exatamente as mesmas regras de fusão e é usada
apenas como *motor de codificação rápido* para tokenizar os ~800M tokens do
corpus. ``tests/test_tokenizer.py`` verifica que as duas codificações coincidem.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import regex as re

EOT = "<|endoftext|>"

# Mesma expressão de pré-tokenização do GPT-2 (e do pré-tokenizador ByteLevel
# da biblioteca `tokenizers`): separa palavras, números, pontuação e espaços.
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


@lru_cache
def bytes_to_unicode() -> dict[int, str]:
    """Mapeia cada byte (0-255) para um caractere unicode imprimível (GPT-2)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def pretokenize(text: str) -> list[str]:
    """Divide o texto em pré-tokens e converte cada um para sua forma em bytes."""
    b2u = bytes_to_unicode()
    return ["".join(b2u[b] for b in m.encode("utf-8")) for m in PAT.findall(text)]


def _count_chunk(texts: list[str]) -> Counter:
    c: Counter = Counter()
    for t in texts:
        c.update(pretokenize(t))
    return c


def count_pretokens(
    texts: Iterable[str], num_workers: int = 1, chunk_size: int = 2000
) -> Counter:
    """Conta a frequência de cada pré-token no corpus (em paralelo se possível)."""

    def chunks() -> Iterator[list[str]]:
        buf: list[str] = []
        for t in texts:
            buf.append(t)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
        if buf:
            yield buf

    total: Counter = Counter()
    if num_workers <= 1:
        for ch in chunks():
            total.update(_count_chunk(ch))
    else:
        with Pool(num_workers) as pool:
            for c in pool.imap_unordered(_count_chunk, chunks()):
                total.update(c)
    return total


def train_bpe(
    word_counts: dict[str, int],
    vocab_size: int,
    special_tokens: tuple[str, ...] = (EOT,),
    min_frequency: int = 2,
    verbose: bool = False,
) -> list[tuple[str, str]]:
    """Aprende as fusões BPE a partir das frequências de pré-tokens.

    Usa contagem incremental de pares + índice par->palavras + heap com
    invalidação preguiçosa, de modo que cada fusão só reprocessa as palavras
    que contêm o par fundido.
    """
    n_merges = vocab_size - 256 - len(special_tokens)
    if n_merges < 0:
        raise ValueError("vocab_size pequeno demais")

    words: list[list[str]] = []
    freqs: list[int] = []
    for w, f in word_counts.items():
        words.append(list(w))
        freqs.append(f)

    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    pair_where: dict[tuple[str, str], set[int]] = defaultdict(set)
    for i, (w, f) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            pair_where[p].add(i)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[str, str]] = []
    # Um mesmo token pode surgir de fusões diferentes (ex.: "ab"+"c" e "a"+"bc");
    # a fusão é registrada, mas só tokens novos contam para o tamanho do vocabulário.
    seen = set(bytes_to_unicode().values())
    while len(seen) - 256 < n_merges and heap:
        neg, pair = heapq.heappop(heap)
        count = pair_counts.get(pair, 0)
        if count != -neg:  # entrada desatualizada
            if count > 0:
                heapq.heappush(heap, (-count, pair))
            continue
        if count < min_frequency:
            break
        merges.append(pair)
        a, b = pair
        ab = a + b
        seen.add(ab)
        changed: set[tuple[str, str]] = set()

        for i in list(pair_where[pair]):
            w, f = words[i], freqs[i]
            # remove as contribuições antigas desta palavra
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
                pair_where[p].discard(i)
                changed.add(p)
            # aplica a fusão
            nw: list[str] = []
            j = 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == a and w[j + 1] == b:
                    nw.append(ab)
                    j += 2
                else:
                    nw.append(w[j])
                    j += 1
            words[i] = nw
            for p in zip(nw, nw[1:]):
                pair_counts[p] += f
                pair_where[p].add(i)
                changed.add(p)

        for p in changed:
            c = pair_counts.get(p, 0)
            if c <= 0:
                pair_counts.pop(p, None)
                pair_where.pop(p, None)
            else:
                heapq.heappush(heap, (-c, p))

        if verbose and len(merges) % 1000 == 0:
            print(f"  {len(seen) - 256}/{n_merges} tokens novos | último: {ab!r} ({count})", flush=True)
    return merges


class BPETokenizer:
    """Tokenizador BPE em nível de bytes (codificação de referência em Python)."""

    def __init__(
        self, merges: list[tuple[str, str]], special_tokens: tuple[str, ...] = (EOT,)
    ) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        b2u = bytes_to_unicode()
        self.u2b = {u: b for b, u in b2u.items()}
        # ids: 0-255 bytes, depois as fusões em ordem, depois tokens especiais
        tokens = [b2u[b] for b in range(256)]
        known = set(tokens)
        for a, b in self.merges:
            if a + b not in known:
                known.add(a + b)
                tokens.append(a + b)
        tokens += list(special_tokens)
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = tokens
        self.special_tokens = {t: self.vocab[t] for t in special_tokens}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: tuple[str, ...] = (EOT,),
        min_frequency: int = 2,
        num_workers: int = 1,
        verbose: bool = False,
    ) -> "BPETokenizer":
        counts = count_pretokens(texts, num_workers=num_workers)
        if verbose:
            print(f"{len(counts):,} pré-tokens únicos", flush=True)
        merges = train_bpe(counts, vocab_size, special_tokens, min_frequency, verbose)
        return cls(merges, special_tokens)

    def _bpe(self, token: str) -> list[int]:
        if token in self._cache:
            return self._cache[token]
        word = list(token)
        while len(word) > 1:
            best = min(zip(word, word[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            a, b = best
            nw: list[str] = []
            j = 0
            while j < len(word):
                if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                    nw.append(a + b)
                    j += 2
                else:
                    nw.append(word[j])
                    j += 1
            word = nw
        ids = [self.vocab[s] for s in word]
        if len(self._cache) < 500_000:
            self._cache[token] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for tok in pretokenize(text):
            ids.extend(self._bpe(tok))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        out = bytearray()
        for i in ids:
            t = self.id_to_token[i]
            if t in self.special_tokens:
                out.extend(t.encode("utf-8"))
            else:
                out.extend(self.u2b[c] for c in t)
        return out.decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- export
    def to_hf_json(self) -> dict:
        """Serializa no formato `tokenizer.json` da biblioteca `tokenizers`."""
        added = [
            {
                "id": i, "content": t, "single_word": False, "lstrip": False,
                "rstrip": False, "normalized": False, "special": True,
            }
            for t, i in self.special_tokens.items()
        ]
        return {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": added,
            "normalizer": None,
            "pre_tokenizer": {
                "type": "ByteLevel", "add_prefix_space": False,
                "trim_offsets": True, "use_regex": True,
            },
            "post_processor": None,
            "decoder": {
                "type": "ByteLevel", "add_prefix_space": False,
                "trim_offsets": True, "use_regex": True,
            },
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": False,
                "ignore_merges": False,
                "vocab": {t: i for t, i in self.vocab.items() if t not in self.special_tokens},
                "merges": [[a, b] for a, b in self.merges],
            },
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_hf_json(), ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        d = json.loads(Path(path).read_text())
        merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in d["model"]["merges"]]
        specials = tuple(t["content"] for t in sorted(d["added_tokens"], key=lambda t: t["id"]))
        return cls(merges, specials)


class Tokenizer:
    """Interface usada no pipeline: codificação rápida via `tokenizers` (Rust)
    carregando o vocabulário/fusões aprendidos por :class:`BPETokenizer`."""

    def __init__(self, path: str | Path) -> None:
        from tokenizers import Tokenizer as HFTokenizer

        self.path = str(path)
        self._tk = HFTokenizer.from_file(self.path)
        self.eot_id = self._tk.token_to_id(EOT)

    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: Iterable[int]) -> str:
        return self._tk.decode(list(ids), skip_special_tokens=False)
