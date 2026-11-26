"""Carregamento do corpus e dos tokens pré-processados (memmap uint16)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

WIKI_DATASET = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.pt"


def iter_documents(
    dataset: str = WIKI_DATASET,
    config: str | None = WIKI_CONFIG,
    text_file: str | None = None,
    shuffle_seed: int | None = None,
    num_docs: int | None = None,
) -> Iterator[str]:
    """Itera sobre os documentos do corpus.

    Por padrão usa a Wikipédia em português do Hugging Face. Com ``text_file``
    lê um arquivo local (um documento por bloco separado por linha em branco).
    """
    if text_file:
        buf: list[str] = []
        n = 0
        with open(text_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    buf.append(line.rstrip("\n"))
                elif buf:
                    yield "\n".join(buf)
                    buf = []
                    n += 1
                    if num_docs and n >= num_docs:
                        return
        if buf:
            yield "\n".join(buf)
        return

    from datasets import load_dataset

    ds = load_dataset(dataset, config, split="train")
    if shuffle_seed is not None:
        ds = ds.shuffle(seed=shuffle_seed)
    if num_docs:
        ds = ds.select(range(min(num_docs, len(ds))))
    for row in ds:
        text = row["text"].strip()
        if not text:
            continue
        title = row.get("title")
        yield f"{title}\n\n{text}" if title else text


def read_meta(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "meta.json").read_text())


class TokenLoader:
    """Percorre o arquivo de tokens em janelas sem sobreposição, em ordem
    embaralhada (uma época = todos os tokens vistos uma vez).

    A posição (``cursor``) é salva no checkpoint, então ao retomar o treino o
    modelo continua exatamente de onde parou, sem rever dados.
    """

    def __init__(
        self, path: str | Path, block_size: int, batch_size: int, device: str, seed: int = 0
    ) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.seed = seed
        self.n_chunks = (len(self.data) - 1) // block_size
        if self.n_chunks < batch_size:
            raise ValueError(f"{path} tem poucos tokens para batch_size={batch_size}")
        self.cursor = 0  # número de sequências já entregues
        self._perm_epoch = -1
        self._perm: np.ndarray | None = None

    @property
    def epoch(self) -> float:
        return self.cursor / self.n_chunks

    def _perm_for(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng(self.seed + epoch).permutation(self.n_chunks)
            self._perm_epoch = epoch
        assert self._perm is not None
        return self._perm

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.block_size
        starts = []
        for _ in range(self.batch_size):
            epoch, pos = divmod(self.cursor, self.n_chunks)
            starts.append(int(self._perm_for(epoch)[pos]) * T)
            self.cursor += 1
        buf = np.stack([self.data[s : s + T + 1] for s in starts]).astype(np.int64)
        xy = torch.from_numpy(buf)
        x, y = xy[:, :-1], xy[:, 1:]
        if self.device.startswith("cuda"):
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y

    def random_batch(self, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch aleatório (usado na avaliação)."""
        T = self.block_size
        starts = rng.integers(0, len(self.data) - T - 1, size=self.batch_size)
        buf = np.stack([self.data[s : s + T + 1] for s in starts]).astype(np.int64)
        xy = torch.from_numpy(buf)
        return xy[:, :-1].to(self.device), xy[:, 1:].to(self.device)
