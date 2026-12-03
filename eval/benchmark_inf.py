import gc
import json
import math
import time
from typing import Dict

import torch
from torch.utils.data import DataLoader

from src.config import ASSETS_DIR, CHECKPOINTS_DIR, DATA_PROCESSED_DIR, ModelConfig
from src.dataset import ChessBinDataset
from src.generate import generate_kv_cache, generate_naive, load_checkpoint
from src.quantize import model_size_mb, quantize_model_int8


@torch.inference_mode()
def measure_val_perplexity(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 48,
) -> float:
    losses = []
    for i, (xb, yb) in enumerate(val_loader):
        if i >= max_batches:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        _, loss, _ = model(xb, targets=yb)
        losses.append(loss.item())
    return math.exp(sum(losses) / len(losses))


@torch.inference_mode()
def benchmark_config(
    label: str,
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    val_loader: DataLoader,
    device: torch.device,
    use_kv_cache: bool,
    gen_tokens: int = 256,
    n_runs: int = 3,
) -> Dict[str, float | str]:
    gen_fn = generate_kv_cache if use_kv_cache else generate_naive
    size_mb = model_size_mb(model)
    batch_size = prompt_ids.shape[0]

    # Warmup pass
    _ = gen_fn(model, prompt_ids, max_new_tokens=8, temperature=0.0, use_amp=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    total_new_tokens = 0
    t0 = time.perf_counter()
    for _ in range(n_runs):
        out = gen_fn(model, prompt_ids, max_new_tokens=gen_tokens, temperature=0.0, use_amp=False)
        total_new_tokens += (out.shape[1] - prompt_ids.shape[1]) * batch_size
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    agg_tok_per_sec = total_new_tokens / max(elapsed, 1e-6)
    seq_tok_per_sec = agg_tok_per_sec / batch_size
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    val_ppl = measure_val_perplexity(model, val_loader, device)

    return {
        "config": label,
        "model_size_mb": round(size_mb, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "agg_tokens_per_sec": round(agg_tok_per_sec, 1),
        "seq_tokens_per_sec": round(seq_tok_per_sec, 1),
        "val_ppl": round(val_ppl, 3),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = CHECKPOINTS_DIR / "best.pt"

    val_ds = ChessBinDataset(DATA_PROCESSED_DIR / "val.bin", context_len=ModelConfig.context_len)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=True)

    # Batch of 16 real 64-token chess prefixes from val.bin
    prompts = torch.stack([val_ds[i][0][:64] for i in range(16)]).to(device)
    results = []

    # 1 & 2. FP32 (No Cache vs. KV-Cache — isolates caching alone)
    model_fp32, _ = load_checkpoint(ckpt_path, device=device)
    results.append(
        benchmark_config("FP32, no cache (baseline)", model_fp32, prompts, val_loader, device, use_kv_cache=False)
    )
    results.append(
        benchmark_config("FP32, KV-cache", model_fp32, prompts, val_loader, device, use_kv_cache=True)
    )
    del model_fp32
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3 & 4. FP16 (No Cache vs. KV-Cache — isolates precision + combined)
    model_fp16, _ = load_checkpoint(ckpt_path, device="cpu")
    model_fp16 = model_fp16.half().to(device)
    results.append(
        benchmark_config("FP16, no cache", model_fp16, prompts, val_loader, device, use_kv_cache=False)
    )
    results.append(
        benchmark_config("FP16, KV-cache", model_fp16, prompts, val_loader, device, use_kv_cache=True)
    )
    del model_fp16
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. INT8 Weights + KV-Cache
    base_model, _ = load_checkpoint(ckpt_path, device="cpu")
    model_int8 = quantize_model_int8(base_model).to(device)
    del base_model
    gc.collect()
    results.append(
        benchmark_config("INT8, KV-cache", model_int8, prompts, val_loader, device, use_kv_cache=True)
    )

    out_path = ASSETS_DIR / "inference_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n### Controlled Inference Ablation (RTX 2050 | Batch=16, Prefill 64 -> Decode 256 tokens)")
    print("Note: Tokens/sec shown as Aggregate (Batch=16) and Per-Sequence; Peak VRAM = PyTorch max_memory_allocated().\n")
    print("| Configuration | Model Size (MB) | Peak Alloc VRAM (MB) | Batch Tok/s | Seq Tok/s | Speedup | Val PPL |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    base_tps = float(results[0]["agg_tokens_per_sec"])
    for r in results:
        speedup = float(r["agg_tokens_per_sec"]) / max(base_tps, 1e-6)
        print(
            f"| **{r['config']}** | {r['model_size_mb']:.2f} | {r['peak_vram_mb']:.2f} | "
            f"{r['agg_tokens_per_sec']:.1f} | {r['seq_tokens_per_sec']:.1f} | {speedup:.2f}x | {r['val_ppl']:.3f} |"
        )
    print(f"\nSaved JSON to {out_path}")


if __name__ == "__main__":
    main()