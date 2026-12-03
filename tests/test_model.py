import math
import pytest
import torch

from src.config import DATA_PROCESSED_DIR, ModelConfig
from src.dataset import ChessBinDataset
from src.model import ChessTransformer


def test_param_count_and_output_shapes():
    cfg = ModelConfig()
    model = ChessTransformer(cfg)
    n_params = model.num_parameters()
    assert 15_000_000 < n_params < 16_500_000, f"Unexpected param count: {n_params:,}"
    assert model.lm_head.weight is model.tok_emb.weight

    idx = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss, kvs = model(idx, targets=idx)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert kvs is None


def test_causal_mask_no_future_leakage():
    torch.manual_seed(0)
    cfg = ModelConfig(n_layers=2, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256)
    model = ChessTransformer(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 20))
    x2 = x1.clone()
    x2[0, 10] = (x2[0, 10] + 1) % cfg.vocab_size  # Mutate future token at pos 10

    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)

    # Positions 0..9 must be strictly identical; pos 10+ should differ
    assert torch.allclose(logits1[:, :10, :], logits2[:, :10, :], atol=0.0, rtol=0.0)
    assert not torch.allclose(logits1[:, 10:, :], logits2[:, 10:, :])


def test_kv_cache_matches_naive_forward():
    torch.manual_seed(0)
    cfg = ModelConfig(n_layers=2, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256)
    model = ChessTransformer(cfg).eval()

    seq = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        naive_logits, _, _ = model(seq)

        # Prefill first 12 tokens, then decode remaining 12 one token at a time
        prefill_logits, _, kvs = model(seq[:, :12], use_cache=True)
        assert kvs is not None
        assert kvs[0][0].shape == (2, cfg.n_kv_heads, 12, cfg.d_model // cfg.n_heads)

        step_logits = [prefill_logits]
        for t in range(12, 24):
            tok_logits, _, kvs = model(seq[:, t : t + 1], past_kvs=kvs, use_cache=True)
            step_logits.append(tok_logits)

        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = (naive_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache mismatch: max_diff={max_diff:.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_toy_overfit_single_batch_fp16_gpu():
    torch.manual_seed(42)
    device = torch.device("cuda")
    cfg = ModelConfig()
    model = ChessTransformer(cfg).to(device)

    ds = ChessBinDataset(DATA_PROCESSED_DIR / "train.bin", context_len=cfg.context_len)
    xs, ys = zip(*(ds[i] for i in range(4)))
    x = torch.stack(xs)[:, :128].to(device)
    y = torch.stack(ys)[:, :128].to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    init_loss = None
    final_loss = float("inf")

    model.train()
    for step in range(200):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, loss, _ = model(x, targets=y)

        assert loss is not None and torch.isfinite(loss), f"Non-finite loss at step {step}"
        val = loss.item()
        if init_loss is None:
            init_loss = val
        final_loss = val

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if final_loss < 0.05:
            break

    expected_init = math.log(cfg.vocab_size)  # ~7.59
    print(f"\n[Toy Overfit] init_loss={init_loss:.3f} (ln(V)={expected_init:.2f}) -> final_loss={final_loss:.4f} in {step + 1} steps")
    assert abs(init_loss - expected_init) < 1.0
    assert final_loss < 0.05, f"Failed to overfit single batch: final_loss={final_loss:.4f}"