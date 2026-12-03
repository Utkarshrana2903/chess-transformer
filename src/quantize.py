import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import ChessTransformer


class Int8Linear(nn.Module):
    """From-scratch INT8 weight-only per-channel symmetric quantized Linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_int8: torch.Tensor,
        scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", weight_int8)  # (out, in), int8
        self.register_buffer("scale", scale)              # (out, 1), float16
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8Linear":
        w = linear.weight.detach().float()
        # Per-output-channel symmetric scale: max(|W_row|) / 127
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        w_int8 = torch.round(w / scale).clamp(-127, 127).to(torch.int8)

        bias = linear.bias.detach().to(torch.float16) if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_int8=w_int8,
            scale=scale.to(torch.float16),
            bias=bias,
        )

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return self.weight_int8.to(dtype) * self.scale.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_int8(model: ChessTransformer) -> ChessTransformer:
    """Returns an FP16+INT8 copy of ChessTransformer with all Transformer block Linears quantized."""
    q_model = copy.deepcopy(model).eval()

    # Quantize all attention (wq, wk, wv, wo) and SwiGLU (w_gate, w_up, w_down) linear layers
    for layer in q_model.layers:
        for parent_name, parent in (("attn", layer.attn), ("ffn", layer.ffn)):
            for attr_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, attr_name, Int8Linear.from_linear(child))

    # Cast remaining non-quantized params (tok_emb / tied lm_head, RMSNorm weights) to FP16
    for param in q_model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(torch.float16)

    return q_model


def model_size_mb(model: nn.Module) -> float:
    """Computes exact in-memory footprint (MB) of unique parameters + persistent buffers."""
    seen = set()
    total_bytes = 0

    for tensor in list(model.parameters()) + list(model.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total_bytes += tensor.numel() * tensor.element_size()

    return total_bytes / (1024.0 * 1024.0)