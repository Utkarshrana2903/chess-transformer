import json
import math
from pathlib import Path

import numpy as np

from src.config import CHECKPOINTS_DIR, DATA_PROCESSED_DIR, ModelConfig


def evaluate_baselines(
    train_bin: Path = DATA_PROCESSED_DIR / "train.bin",
    val_bin: Path = DATA_PROCESSED_DIR / "val.bin",
    vocab_size: int = ModelConfig.vocab_size,
    smoothing: float = 0.1,
) -> dict:
    train_ids = np.memmap(train_bin, dtype=np.uint16, mode="r").astype(np.int64)
    val_ids = np.memmap(val_bin, dtype=np.uint16, mode="r").astype(np.int64)

    # 1. Uniform random baseline
    uniform_nll = math.log(vocab_size)
    uniform_ppl = float(vocab_size)

    # 2. Unigram baseline (Laplace-smoothed token frequencies)
    uni_counts = np.bincount(train_ids, minlength=vocab_size).astype(np.float64)
    uni_probs = (uni_counts + smoothing) / (uni_counts.sum() + smoothing * vocab_size)
    unigram_nll = float(-np.mean(np.log(uni_probs[val_ids[1:]])))
    unigram_ppl = math.exp(unigram_nll)

    # 3. Bigram baseline P(t_i | t_{i-1})
    pair_idx = train_ids[:-1] * vocab_size + train_ids[1:]
    bi_counts = np.bincount(pair_idx, minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)
    row_sums = bi_counts.sum(axis=1, dtype=np.float64)

    val_prev = val_ids[:-1]
    val_next = val_ids[1:]
    val_probs = (bi_counts[val_prev, val_next] + smoothing) / (row_sums[val_prev] + smoothing * vocab_size)
    bigram_nll = float(-np.mean(np.log(val_probs)))
    bigram_ppl = math.exp(bigram_nll)

    results = {
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "smoothing": smoothing,
        "uniform": {"val_loss": round(uniform_nll, 4), "val_ppl": round(uniform_ppl, 2)},
        "unigram": {"val_loss": round(unigram_nll, 4), "val_ppl": round(unigram_ppl, 2)},
        "bigram": {"val_loss": round(bigram_nll, 4), "val_ppl": round(bigram_ppl, 2)},
    }

    out_path = CHECKPOINTS_DIR / "baseline_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== Baseline Validation Metrics (val.bin) ===")
    print(f"| Baseline | Val Loss (NLL) | Val Perplexity |")
    print(f"| :--- | :---: | :---: |")
    print(f"| Uniform Random | {uniform_nll:.4f} | {uniform_ppl:.2f} |")
    print(f"| Unigram (smoothed) | {unigram_nll:.4f} | {unigram_ppl:.2f} |")
    print(f"| Bigram (smoothed) | {bigram_nll:.4f} | {bigram_ppl:.2f} |")
    print(f"\nSaved to {out_path}")
    return results


if __name__ == "__main__":
    evaluate_baselines()