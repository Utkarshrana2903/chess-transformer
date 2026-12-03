# ChessTransformer — Scratch Decoder-Only Chess LLM & Inference Systems Benchmark

A **15.71M-parameter Llama-style decoder-only Transformer** implemented from scratch in pure PyTorch (`nn.Linear`, `nn.Embedding`, `nn.Parameter` only) and trained on **~250,000 Lichess standard rated games (1800+ Elo)** using a deterministic **1,974-token UCI move vocabulary**.

> **Project Scope & Identity:** This is a **Transformer systems and sequence-modeling project** using chess as a strict, verifiable formal domain—not a competitive chess engine. The model receives **only historical UCI move tokens** (zero board tensors, rule masks, or lookahead search during training or unconstrained inference).

---

## Architecture & Source-Code Audit Map

```text
UCI Token History [<BOS>, <OUTCOME>, e2e4, e7e5, ...] (Vocab = 1,974, Context = 512)
 └──► Tied Token Embedding (384-d)
       └──► 8x Transformer Decoder Blocks:
             ├── Pre-Norm RMSNorm ──► GQA (6 Query Heads / 2 KV Heads, Head Dim = 64) + RoPE
             └── Pre-Norm RMSNorm ──► SwiGLU MLP (384 -> 1024 -> 384)
       └──► Final RMSNorm ──► Weight-Tied LM Head (1,974 Logits)
```

| Component                      | Implementation File               | Verification Test         | Design Details                                             |
| :----------------------------- | :-------------------------------- | :------------------------ | :--------------------------------------------------------- |
| **UCI Tokenizer**              | `src/tokenizer.py`                | `tests/test_tokenizer.py` | `1,974` tokens (`uint16`), lossless 500-game roundtrip     |
| **RMSNorm, RoPE, SwiGLU, GQA** | `src/model.py`                    | `tests/test_model.py`     | `15.71M` params, strict causal mask, weight-tied LM head   |
| **GQA KV-Cache**               | `src/model.py`, `src/generate.py` | `tests/test_inference.py` | Exact logit equivalence (`max_diff = 1.05e-05` vs. naive)  |
| **INT8 Quantization**          | `src/quantize.py`                 | `tests/test_inference.py` | Per-channel symmetric `int8` weights (`3.78x` compression) |
| **Training Loop**              | `src/train.py`                    | `tests/test_model.py`     | AdamW (2D-only decay), cosine LR + warmup, FP16 AMP        |

---

## Dataset Provenance & Reproducibility

- **Source Data:** Standard rated games downloaded from the [Lichess Open Database](https://database.lichess.org/) (`.pgn.zst`), filtered to games where **both players are rated >= 1800 Elo** with valid terminations (`1-0`, `0-1`, `1/2-1/2`) and >= 10 plies.
- **Game-Level Split (Zero Leakage):** ~250,000 parsed games are shuffled at the **whole-game level** (`seed = 42`) and split **95% train / 5% validation** before serialization into flat `uint16` memory-mapped binaries:
  - `data/processed/train.bin`: `19,643,904(~19.6 M)` tokens
  - `data/processed/val.bin`: `1,033,890(~1.03 M)` tokens
- **Training Configuration (`src/config.py`):**
  - `d_model = 384`, `n_layers = 8`, `n_heads = 6` (Q), `n_kv_heads = 2` (KV), `d_ff = 1280, `context_len = 512`
  - Optimizer: `AdamW(lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)` applied strictly to 2D weight tensors (`0.0` decay on 1D RMSNorm gains), `500`-step linear warmup, cosine decay to `6e-5`, gradient clipping (`max_norm = 1.0`), `FP16` mixed precision.
  - Budget: `4,000` optimizer steps (`131.1M` tokens seen); best checkpoint saved at **step `3,750`** (`val_loss = 2.2735`, `val_ppl = 9.71`).
- **Hardware & Environment:** NVIDIA RTX 2050 Laptop GPU (`4 GB` VRAM), Windows 11, Python `3.12.10`, PyTorch with CUDA `12.x`, `python-chess`, Stockfish `19`.
- **Saved Benchmark Artifacts:** All reported tables are backed by committed JSON outputs in `assets/` (`chess_eval.json`, `diagnostics_report.json`, `phase_familiarity_report.json`, `inference_benchmark.json`, `self_play_report.json`).

---

## 1. Language Modeling & Contextual Legality (`val.bin`, `n = 1,000` Unseen Probes)

To verify that the Transformer tracks multi-move board state transitions rather than shallow move-frequency statistics, unconstrained Top-1 and Top-5 legality is compared against statistical baselines fitted on `train.bin` across **`n = 1,000` held-out `val.bin` prefixes**:

| Model / Baseline                             | Val Loss (NLL) | Val Perplexity | Top-1 Legal % (`n = 1,000`) | Top-5 Contains Legal % (`n = 1,000`) |
| :------------------------------------------- | :------------: | :------------: | :-------------------------: | :----------------------------------: |
| Uniform Random (`1 / 1974`)                  |     7.5878     |    1974.00     |      ~0.0% (`~0/1000`)      |                  —                   |
| Unigram Baseline (`P(m)`)                    |     6.5891     |     727.11     |      5.70% (`57/1000`)      |         29.70% (`297/1000`)          |
| Bigram Baseline (`P(m_t \| m_{t-1})`)        |     5.4152     |     224.81     |     24.60% (`246/1000`)     |         67.40% (`674/1000`)          |
| **ChessTransformer (`best.pt`, step 3,750)** |   **2.2735**   |    **9.71**    |   **96.70%** (`967/1000`)   |       **99.80%** (`998/1000`)        |

![Training Curves](assets/training_curves.png)

---

## 2. Unconstrained vs. Legal-Masked Gameplay & Stockfish Ladder

At every turn, raw unconstrained logits over all 1,974 tokens are inspected _before_ any board masking to log true raw legality. Because a ~96% per-move legal rate compounds over a 40-turn horizon ($0.96^{40} \approx 19.5\%$), legal-move masking is evaluated separately as a decoding constraint.

### A. Controlled 2x2 Ablation: Temperature x Legal Masking (`n = 40` Seed-Matched Games vs. Random)

| Configuration                             | Games (`n`) |  W / D / L  | Illegal Forfeits | Score % | 95% Wilson CI  | Raw Top-1 Legal % | Raw Chosen Legal % | Avg Plies |
| :---------------------------------------- | :---------: | :---------: | :--------------: | :-----: | :------------: | :---------------: | :----------------: | :-------: |
| **A: Greedy (`temp=0.0`), Unconstrained** |     40      | 6 / 1 / 33  |      33/40       |  16.2%  | [7.9%, 30.5%]  |      95.97%       |       95.97%       |   39.6    |
| **B: Sample (`temp=0.2`), Unconstrained** |     40      | 8 / 0 / 32  |      32/40       |  20.0%  | [10.5%, 34.8%] |      95.47%       |       96.18%       |   40.6    |
| **C: Greedy (`temp=0.0`), Legal-Masked**  |     40      | 22 / 18 / 0 |       0/40       |  77.5%  | [62.5%, 87.7%] |      88.87%       |       88.87%       |   84.5    |
| **D: Sample (`temp=0.2`), Legal-Masked**  |     40      | 27 / 13 / 0 |       0/40       |  83.8%  | [69.5%, 92.1%] |      88.61%       |       89.00%       |   76.5    |

- **Key Finding:** The model never gets checkmated by Random (`0` checkmate losses across all `160` games); all losses in A and B are first-illegal-move forfeits around ply 40. Sampling (`temp=0.2`) vs. greedy (`temp=0.0`) has negligible impact on raw legality (`95.47%` vs. `95.97%`), and their 95% Wilson CIs overlap.

### B. Stockfish Search-Budget Evaluation (`n = 50` Color-Swapped Games/Setting, Legal-Masked, `temp=0.0`)

| Opponent Configuration           | Games (`n`) |  W / D / L  | Score % | 95% Wilson CI | Raw Legal % | Avg Plies |
| :------------------------------- | :---------: | :---------: | :-----: | :-----------: | :---------: | :-------: |
| **Stockfish (Skill 0, depth 1)** |     50      | 1 / 14 / 35 |  16.0%  | [8.3%, 28.5%] |   85.08%    |   103.2   |
| **Stockfish (Full, nodes=10)**   |     50      | 0 / 0 / 50  |  0.0%   | [0.0%, 7.1%]  |   94.60%    |   56.0    |
| **Stockfish (Full, nodes=100)**  |     50      | 2 / 3 / 45  |  7.0%   | [2.5%, 17.6%] |   86.52%    |   77.3    |
| **Stockfish (Full, depth=1)**    |     50      | 0 / 1 / 49  |  1.0%   | [0.0%, 9.0%]  |   94.81%    |   55.9    |
| **Stockfish (Full, depth=2)**    |     50      | 0 / 4 / 46  |  4.0%   | [1.1%, 13.5%] |   82.01%    |   89.8    |

_(A separate `n = 100` game match at `temp=0.2` against Stockfish Skill 0, depth 1 scored `2 / 27 / 71` = `15.5%`, 95% CI `[9.7%, 23.8%]`, with `86.49%` raw legality.)_

---

## 3. Distribution Shift & Stratified Error Analysis (`n = 5,140` Evaluated Turns)

To separate exact sequence familiarity from game-phase difficulty, material asymmetry, and branching complexity, **`n = 5,140` model turns** (`30` games each across Self-Play, vs. Random, and vs. Stockfish) were stratified against exact move-prefix matches in `train.bin`:

| Game Phase     |     Exact Prefix in Train?     | Sample Turns (`n`) |   Raw Top-1 Legal %    | Avg Ply | Avg Legal Moves | Avg \|Mat Imb\| |
| :------------- | :----------------------------: | :----------------: | :--------------------: | :-----: | :-------------: | :-------------: |
| **Opening**    |         Seen in train          |      **525**       |  100.00% (`525/525`)   |   7.5   |      31.1       |       0.2       |
| **Opening**    |             Unseen             |      **555**       |   98.92% (`549/555`)   |  13.1   |      36.0       |       1.1       |
| **Middlegame** | Seen in train _(small sample)_ |       **32**       |   100.00% (`32/32`)    |  23.1   |      37.8       |       0.5       |
| **Middlegame** |             Unseen             |     **2,297**      | 90.51% (`2,079/2,297`) |  42.1   |      39.1       |       7.4       |
| **Endgame**    |         Seen in train          |       **0**        |      N/A (`0/0`)       |    —    |        —        |        —        |
| **Endgame**    |             Unseen             |     **1,731**      | 84.17% (`1,457/1,731`) |  74.2   |      21.7       |       8.3       |

- **Sample-size transparency:** Exact prefix matches occur almost exclusively in the Opening (`n = 525`); Middlegames have only `n = 32` seen prefixes and Endgames have `n = 0`, so middlegame/endgame generalization should be judged primarily on the large unseen cohorts (`n = 2,297` and `n = 1,731`).
- **What drives errors:** Sequence novelty alone does not break legality—unseen openings (`98.92%`, `n = 555`) and balanced unseen middlegames (`96.11%`, `n = 1,055`) remain near-perfect. Errors concentrate when **high material imbalance (`7+` pts: `83.14%` middlegame [`n = 771`] / `81.26%` endgame [`n = 854`])** combines with **low-mobility positions (`1-15` legal moves: `76.69%` middlegame [`n = 133`] / `79.69%` endgame [`n = 655`])**, where checks, pins, and king-only escapes require exact geometric board tracking.
- **Self-play blunder audit (`assets/self_play_report.json`):** Plays 20+ plies of coherent Sicilian and Italian Game theory with zero early blunders and executes pawn promotions (`c8=Q`, `g8=Q`, `h1=Q`) and checkmates (`Rxb2#`), while exhibiting search-free failure modes in late endgames (`3.6` uncompensated piece blunders/game across `5` games, primarily "blind checks" onto king-defended squares such as `Qxh7+ Kxh7`).

---

## 4. Controlled Inference Systems Ablation (RTX 2050)

Benchmarked on an **NVIDIA RTX 2050 (`4 GB` VRAM)** with `batch_size = 16`, `prefill = 64` tokens, and `decode = 256` tokens (`1` warmup pass, `3` timed runs with `torch.cuda.synchronize()`). Peak VRAM measures PyTorch `torch.cuda.max_memory_allocated()`.

| Configuration                 | Model Size (MB) | Peak Alloc VRAM (MB) | Aggregate Tok/s (B=16) | Per-Seq Tok/s |  Speedup  | Val PPL |
| :---------------------------- | :-------------: | :------------------: | :--------------------: | :-----------: | :-------: | :-----: |
| **FP32, no cache (baseline)** |      60.04      |        203.35        |         237.8          |     14.9      |   1.00x   |  9.683  |
| **FP32, KV-cache**            |      60.04      |        164.24        |         628.1          |     39.3      |   2.64x   |  9.683  |
| **FP16, no cache**            |      30.02      |        103.29        |         432.4          |     27.0      |   1.82x   |  9.683  |
| **FP16, KV-cache**            |      30.02      |        88.06         |       **685.8**        |   **42.9**    | **2.88x** |  9.683  |
| **INT8, KV-cache**            |    **15.89**    |      **72.56**       |         360.5          |     22.5      |   1.52x   |  9.685  |

_(Under peak GPU boost clocks, `FP16, KV-cache` reached `1,499.2` batch tok/s = `6.26x` over the `239.3` tok/s FP32 baseline.)_

- **Isolating KV-cache vs. precision:** Custom GQA KV-caching alone delivers **2.64x** speedup (`237.8 -> 628.1` batch tok/s), while FP16 adds **1.09x** additional throughput and halves weight memory.
- **INT8 memory vs. compute trade-off:** Per-channel symmetric INT8 quantization compresses model weights **3.78x** (`60.04 MB -> 15.89 MB`) and cuts peak allocated VRAM to **72.56 MB** with only `+0.002` perplexity drift (`9.683 -> 9.685`), trading throughput due to eager PyTorch on-the-fly dequantization overhead.

---

## 5. Verification Suite (`pytest -v`)

**10 / 10 automated tests passing:**

- `tests/test_tokenizer.py`: Vocabulary bounds (`uint16`), edge-case UCI tokens (castling, promotions, en passant), lossless 500-game roundtrip, save/load persistence.
- `tests/test_model.py`: Exact parameter count (`15.71M`) & tensor shapes, strict causal mask zero-future-leakage check, KV-cache vs. naive forward logit equivalence, FP16 mixed-precision single-batch convergence.
- `tests/test_inference.py`: Trained checkpoint KV-cache logit equivalence (`max_logit_diff = 1.05e-05`) and INT8 compression/perplexity bounds.

---

## Quickstart

```bash
# 1. Setup virtual environment & dependencies
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated verification suite
pytest -v

# 3. Play interactively or run automated self-play blunder diagnostics
python play.py --color white --temperature 0.2
python play.py --purist                  # Stop immediately on any raw illegal prediction
python play.py --self-play --games 5     # Log full move history & uncompensated blunders

# 4. Reproduce evaluation & inference benchmarks
python -m eval.eval_chess --games 50 --probes 1000
python -m eval.eval_diagnostics --probes 1000 --ablation-games 40 --length-games 30
python -m eval.eval_phase_familiarity --games 30 --max-plies 100
python -m eval.benchmark_inf
```
