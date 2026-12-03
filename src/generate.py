from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.config import ModelConfig
from src.model import ChessTransformer


def load_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cuda",
) -> Tuple[ChessTransformer, dict]:
    """Loads a frozen ChessTransformer checkpoint onto the target device without leaking optimizer VRAM."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = ChessTransformer(mcfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    return model, ckpt


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
) -> torch.Tensor:
    """Samples the next token ID from last-step logits of shape (B, vocab_size)."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.size(-1):
        v, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = v[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = F.softmax(scaled.float(), dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def generate_naive(
    model: ChessTransformer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 60,
    temperature: float = 0.0,
    top_k: int = 0,
    eos_id: Optional[int] = None,
    use_amp: bool = False,
) -> torch.Tensor:
    """Baseline O(N^2) autoregressive decoding: recomputes full sequence every step."""
    device = prompt_ids.device
    seq = prompt_ids.clone()
    amp_enabled = use_amp and device.type == "cuda"

    for _ in range(max_new_tokens):
        if seq.shape[1] >= model.cfg.context_len:
            break
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits, _, _ = model(seq, use_cache=False)
        next_tok = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
        seq = torch.cat([seq, next_tok], dim=1)
        if eos_id is not None and seq.shape[0] == 1 and int(next_tok.item()) == eos_id:
            break

    return seq


@torch.inference_mode()
def generate_kv_cache(
    model: ChessTransformer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 60,
    temperature: float = 0.0,
    top_k: int = 0,
    eos_id: Optional[int] = None,
    use_amp: bool = False,
) -> torch.Tensor:
    """Two-phase O(N) autoregressive decoding: 1x Prefill + 1-token Decode with GQA KV-Cache."""
    device = prompt_ids.device
    seq = prompt_ids.clone()
    amp_enabled = use_amp and device.type == "cuda"

    # Phase 1: Prefill full prompt and populate KV cache across all layers
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
        logits, _, past_kvs = model(seq, past_kvs=None, use_cache=True)

    next_tok = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
    seq = torch.cat([seq, next_tok], dim=1)

    if eos_id is not None and seq.shape[0] == 1 and int(next_tok.item()) == eos_id:
        return seq

    # Phase 2: Incremental single-token decode using cached Keys & Values
    for _ in range(max_new_tokens - 1):
        if seq.shape[1] >= model.cfg.context_len:
            break
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            logits, _, past_kvs = model(next_tok, past_kvs=past_kvs, use_cache=True)
        next_tok = sample_next_token(logits[:, -1, :], temperature=temperature, top_k=top_k)
        seq = torch.cat([seq, next_tok], dim=1)
        if eos_id is not None and seq.shape[0] == 1 and int(next_tok.item()) == eos_id:
            break

    return seq