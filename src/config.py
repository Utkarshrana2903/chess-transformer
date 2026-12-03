from dataclasses import dataclass
from pathlib import Path

# --- Project Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
ASSETS_DIR = ROOT_DIR / "assets"
STOCKFISH_PATH = ROOT_DIR / "tools" / "stockfish" / "stockfish.exe"

for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, CHECKPOINTS_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """~15.7M parameter Llama-style decoder-only Transformer for chess UCI moves."""
    vocab_size: int = 1974       # 6 special tokens + 1,968 all possible legal UCI moves
    d_model: int = 384           # Divisible by 6 heads -> head_dim = 64 (Tensor Core friendly)
    n_layers: int = 8            # Deep enough to track board state & multi-move tactics
    n_heads: int = 6             # Query heads
    n_kv_heads: int = 2          # Key/Value heads (3x KV-cache compression via GQA)
    d_ff: int = 1280             # SwiGLU hidden dim (multiple of 256)
    context_len: int = 512       # ~250 full moves per context window
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0         # Standard for pretraining on large move corpora
    tie_weights: bool = True     # Share weights between token embedding and LM head


@dataclass
class TrainConfig:
    """Mixed-precision training config sized for a 4 GB VRAM RTX 2050."""
    batch_size: int = 16         # Micro-batch size
    grad_accum_steps: int = 4    # Effective batch = 64 seqs (~32,768 tokens/step)
    max_steps: int = 10000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1    # Applied only to 2D weight matrices (not norms/biases)
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 40
    save_interval: int = 1000
    seed: int = 42