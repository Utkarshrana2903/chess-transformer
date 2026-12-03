import math
import pytest
import torch
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, DATA_PROCESSED_DIR, ModelConfig
from src.dataset import ChessBinDataset
from src.generate import generate_kv_cache, generate_naive, load_checkpoint
from src.quantize import Int8Linear, model_size_mb, quantize_model_int8
from src.tokenizer import UCITokenizer

BEST_CKPT = CHECKPOINTS_DIR / "best.pt"


@pytest.mark.skipif(not BEST_CKPT.exists(), reason="Requires trained checkpoints/best.pt")
def test_kv_cache_exact_equivalence_on_trained_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(BEST_CKPT, device=device)
    tok = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")

    prompt = [tok.bos_id, tok.w_win_id] + tok.encode_moves(["e2e4", "e7e5", "g1f3", "b8c6"])
    prompt_t = torch.tensor([prompt], dtype=torch.long, device=device)

    naive_seq = generate_naive(model, prompt_t, max_new_tokens=50, temperature=0.0, eos_id=tok.eos_id)
    kv_seq = generate_kv_cache(model, prompt_t, max_new_tokens=50, temperature=0.0, eos_id=tok.eos_id)

    assert torch.equal(naive_seq, kv_seq), "Greedy token mismatch between Naive and KV-Cache!"

    # Also verify raw logits equivalence across the generated sequence
    with torch.inference_mode():
        naive_logits, _, _ = model(naive_seq, use_cache=False)
        prefill_logits, _, kvs = model(naive_seq[:, : len(prompt)], use_cache=True)
        steps = [prefill_logits]
        for t in range(len(prompt), naive_seq.shape[1]):
            step_logits, _, kvs = model(naive_seq[:, t : t + 1], past_kvs=kvs, use_cache=True)
            steps.append(step_logits)
        kv_logits = torch.cat(steps, dim=1)

    max_diff = (naive_logits - kv_logits).abs().max().item()
    print(f"\n[KV-Cache Check] Generated {naive_seq.shape[1] - len(prompt)} moves | max_logit_diff={max_diff:.2e}")
    print("Sample continuation:", " ".join(tok.decode(kv_seq[0].tolist())[:20]))
    assert max_diff < 1e-4, f"KV-cache logit drift too high: {max_diff}"


@pytest.mark.skipif(not BEST_CKPT.exists(), reason="Requires trained checkpoints/best.pt")
def test_int8_quantization_size_and_perplexity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_fp32, _ = load_checkpoint(BEST_CKPT, device=device)
    size_fp32 = model_size_mb(model_fp32)

    model_int8 = quantize_model_int8(model_fp32).to(device)
    size_int8 = model_size_mb(model_int8)

    int8_layers = [m for m in model_int8.modules() if isinstance(m, Int8Linear)]
    assert len(int8_layers) == model_fp32.cfg.n_layers * 7
    assert all(m.weight_int8.dtype == torch.int8 for m in int8_layers)
    assert size_int8 < size_fp32 * 0.30, f"Expected >3.3x compression, got {size_fp32:.2f} -> {size_int8:.2f} MB"

    # Evaluate validation perplexity: FP16 vs INT8
    val_ds = ChessBinDataset(DATA_PROCESSED_DIR / "val.bin", context_len=ModelConfig.context_len)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=True)

    @torch.inference_mode()
    def eval_ppl(m, autocast_fp16: bool) -> float:
        losses = []
        for i, (xb, yb) in enumerate(val_loader):
            if i >= 25:
                break
            xb, yb = xb.to(device), yb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=autocast_fp16 and device.type == "cuda"):
                _, loss, _ = m(xb, targets=yb)
            losses.append(loss.item())
        return math.exp(sum(losses) / len(losses))

    ppl_fp16 = eval_ppl(model_fp32, autocast_fp16=True)
    ppl_int8 = eval_ppl(model_int8, autocast_fp16=True)
    delta = abs(ppl_int8 - ppl_fp16)

    print(f"\n[INT8 Check] Size: {size_fp32:.2f} MB (FP32) -> {size_int8:.2f} MB (INT8, {size_fp32 / size_int8:.2f}x smaller)")
    print(f"[INT8 Check] Val PPL: FP16={ppl_fp16:.3f} vs INT8={ppl_int8:.3f} (delta={delta:+.4f})")
    assert delta < 0.15, f"INT8 perplexity degradation too high: {delta:.4f}"