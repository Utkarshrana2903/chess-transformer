import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig

KVCache = Tuple[torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean-centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.type_as(x)) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes cos/sin tables of shape (max_seq_len, head_dim // 2)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies rotary embeddings to x of shape (B, n_heads, T, head_dim)."""
    orig_dtype = x.dtype
    x_fp32 = x.float()
    half = x_fp32.shape[-1] // 2
    x1, x2 = x_fp32[..., :half], x_fp32[..., half:]

    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin = sin.unsqueeze(0).unsqueeze(0)

    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(orig_dtype)


class GroupedQueryAttention(nn.Module):
    """Multi-head attention with shared KV heads (GQA) and native KV-cache support."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Concatenate onto cached KV tensors BEFORE expanding heads (saves 3x cache VRAM)
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        # Expand KV heads to match Query heads
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        # Causal mask handling:
        # - Full prefill/training (past_kv is None): fast native is_causal=True
        # - Single-token decode (seq_len == 1 with cache): no mask needed (attends to all past + self)
        # - Multi-token chunked decode: explicit causal mask
        if past_kv is None:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn,
                dropout_p=0.0,
                is_causal=False,
            )
        else:
            total_len = k_attn.shape[2]
            past_len = total_len - seq_len
            mask = torch.ones((seq_len, total_len), dtype=torch.bool, device=x.device)
            mask[:, past_len:] = torch.tril(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
            )
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn,
                attn_mask=mask,
                dropout_p=0.0,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.wo(attn_out), present_kv


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-Norm decoder block: RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU -> Residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        h, present_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, present_kv


class ChessTransformer(nn.Module):
    """Decoder-only Transformer built from scratch in pure PyTorch."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_freqs(head_dim, cfg.context_len, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Scale residual output projections for stable deep initialization
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(layer.ffn.w_down.weight, mean=0.0, std=residual_std)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[KVCache]]]:
        _, seq_len = idx.shape
        start_pos = past_kvs[0][0].shape[2] if past_kvs is not None else 0

        if start_pos + seq_len > self.cfg.context_len:
            raise ValueError(
                f"Sequence length {start_pos + seq_len} exceeds context_len={self.cfg.context_len}"
            )

        cos = self.rope_cos[start_pos : start_pos + seq_len]
        sin = self.rope_sin[start_pos : start_pos + seq_len]

        x = self.tok_emb(idx)
        present_kvs: Optional[List[KVCache]] = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, layer_present = layer(x, cos, sin, past_kv=layer_past, use_cache=use_cache)
            if use_cache and present_kvs is not None and layer_present is not None:
                present_kvs.append(layer_present)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, present_kvs