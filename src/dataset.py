import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import DATA_PROCESSED_DIR, ModelConfig, TrainConfig
from src.tokenizer import UCITokenizer


class ChessBinDataset(Dataset):
    """Zero-copy memory-mapped uint16 token dataset for autoregressive training."""

    def __init__(self, bin_path: str | Path, context_len: int = ModelConfig.context_len):
        self.bin_path = Path(bin_path)
        self.context_len = context_len
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Binary shard not found: {self.bin_path}")

        self.total_tokens = self.bin_path.stat().st_size // np.dtype(np.uint16).itemsize
        self.num_samples = (self.total_tokens - 1) // self.context_len
        if self.num_samples <= 0:
            raise ValueError(
                f"Shard {self.bin_path} has only {self.total_tokens} tokens "
                f"(need at least {self.context_len + 1})."
            )
        self._data: Optional[np.memmap] = None

    def _get_memmap(self) -> np.memmap:
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._data

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self._get_memmap()
        start = idx * self.context_len
        chunk = np.asarray(data[start : start + self.context_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


if __name__ == "__main__":
    train_bin = DATA_PROCESSED_DIR / "train.bin"
    val_bin = DATA_PROCESSED_DIR / "val.bin"
    tok = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")

    ds = ChessBinDataset(train_bin, context_len=ModelConfig.context_len)
    val_ds = ChessBinDataset(val_bin, context_len=ModelConfig.context_len)
    loader = DataLoader(ds, batch_size=TrainConfig.batch_size, shuffle=True, pin_memory=True)

    # Verify next-token shift and decode a sample snippet
    x0, y0 = ds[0]
    assert torch.equal(x0[1:], y0[:-1]), "Target shift mismatch!"
    print(f"Train samples: {len(ds):,} ({ds.total_tokens:,} tokens)")
    print(f"Val samples:   {len(val_ds):,} ({val_ds.total_tokens:,} tokens)")
    print("First 18 tokens decoded:", " ".join(tok.decode(x0[:18].tolist())))

    # Measure batch loading overhead over 200 batches
    t0 = time.perf_counter()
    n_batches = min(200, len(loader))
    for i, (xb, yb) in enumerate(loader):
        if i + 1 >= n_batches:
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"DataLoader speed: {elapsed_ms / n_batches:.3f} ms/batch (batch shape={tuple(xb.shape)})")