import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import chess
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, DATA_PROCESSED_DIR, ModelConfig, TrainConfig
from src.dataset import ChessBinDataset
from src.model import ChessTransformer
from src.tokenizer import UCITokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_optimizer(model: ChessTransformer, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Applies weight decay strictly to 2D+ weight matrices; 0.0 to 1D norms/biases."""
    decay_params = []
    nodecay_params = []
    seen = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def extract_val_board_probes(
    val_bin: Path,
    tokenizer: UCITokenizer,
    n_probes: int = 200,
    seed: int = 42,
) -> List[Tuple[List[int], chess.Board]]:
    """Extracts (prefix_token_ids, board_state) pairs from held-out val.bin games."""
    ids = np.memmap(val_bin, dtype=np.uint16, mode="r")
    bos_positions = np.where(ids == tokenizer.bos_id)[0]
    rng = random.Random(seed)
    probes: List[Tuple[List[int], chess.Board]] = []

    for idx in range(len(bos_positions) - 1):
        start = int(bos_positions[idx])
        end = int(bos_positions[idx + 1])
        game_tokens = ids[start:end].tolist()
        if len(game_tokens) < 16:
            continue

        # Format: [<BOS>, <RESULT>, m_0, m_1, ..., <EOS>]
        move_tokens = game_tokens[2:]
        if move_tokens and move_tokens[-1] == tokenizer.eos_id:
            move_tokens = move_tokens[:-1]
        if len(move_tokens) < 12:
            continue

        cut = rng.randint(4, min(len(move_tokens) - 1, 60))
        board = chess.Board()
        valid = True
        for tid in move_tokens[:cut]:
            uci = tokenizer.id_to_token[tid]
            try:
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    valid = False
                    break
                board.push(move)
            except ValueError:
                valid = False
                break

        if valid and not board.is_game_over():
            prefix = game_tokens[: 2 + cut]
            probes.append((prefix, board))
            if len(probes) >= n_probes:
                break

    return probes


@torch.no_grad()
def evaluate_model(
    model: ChessTransformer,
    val_loader: DataLoader,
    probes: List[Tuple[List[int], chess.Board]],
    tokenizer: UCITokenizer,
    device: torch.device,
    eval_batches: int = 40,
) -> Tuple[float, float, float]:
    """Returns (val_loss, val_perplexity, illegal_move_rate)."""
    model.eval()
    losses = []

    for i, (xb, yb) in enumerate(val_loader):
        if i >= eval_batches:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            _, loss, _ = model(xb, targets=yb)
        if loss is not None:
            losses.append(loss.item())

    val_loss = float(np.mean(losses))
    val_ppl = math.exp(min(val_loss, 20.0))

    # Measure greedy illegal move rate on held-out board states
    illegal = 0
    for prefix, board in probes:
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _, _ = model(inp)
        pred_id = int(torch.argmax(logits[0, -1]).item())
        pred_tok = tokenizer.id_to_token[pred_id]
        try:
            move = chess.Move.from_uci(pred_tok)
            if move not in board.legal_moves:
                illegal += 1
        except ValueError:
            illegal += 1

    illegal_rate = illegal / max(1, len(probes))
    model.train()
    return val_loss, val_ppl, illegal_rate


def save_checkpoint(
    path: Path,
    model: ChessTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    val_loss: float,
    illegal_rate: float,
    mcfg: ModelConfig,
    tcfg: TrainConfig,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "val_loss": val_loss,
        "illegal_rate": illegal_rate,
        "model_config": asdict(mcfg),
        "train_config": asdict(tcfg),
    }
    torch.save(payload, path)


def train(args: argparse.Namespace) -> None:
    mcfg = ModelConfig()
    tcfg = TrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=min(args.warmup_steps, max(10, args.max_steps // 10)),
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        seed=args.seed,
    )
    set_seed(tcfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")
    train_ds = ChessBinDataset(DATA_PROCESSED_DIR / "train.bin", context_len=mcfg.context_len)
    val_ds = ChessBinDataset(DATA_PROCESSED_DIR / "val.bin", context_len=mcfg.context_len)

    train_loader = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False, drop_last=True, pin_memory=True)
    probes = extract_val_board_probes(DATA_PROCESSED_DIR / "val.bin", tokenizer, n_probes=args.eval_probes)

    model = ChessTransformer(mcfg).to(device)
    optimizer = configure_optimizer(model, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    history: List[dict] = []
    log_path = CHECKPOINTS_DIR / "train_log.json"

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_val_loss = float(ckpt.get("val_loss", float("inf")))
        if log_path.exists():
            history = json.loads(log_path.read_text(encoding="utf-8"))
        print(f"Resumed from {args.resume} at step {start_step} ({tokens_seen:,} tokens)")

    tokens_per_step = tcfg.batch_size * mcfg.context_len * tcfg.grad_accum_steps
    print(f"Device: {device} | Params: {model.num_parameters():,} | Tokens/step: {tokens_per_step:,}")
    print(f"Max steps: {tcfg.max_steps} (~{tcfg.max_steps * tokens_per_step / 1e6:.1f}M tokens) | Probes: {len(probes)}")

    # Step 0 evaluation (captures untrained ~98% illegal move baseline)
    if start_step == 0:
        v_loss, v_ppl, ill_rate = evaluate_model(model, val_loader, probes, tokenizer, device, tcfg.eval_batches)
        print(f"[Step    0] val_loss={v_loss:.4f} | val_ppl={v_ppl:7.2f} | illegal_rate={ill_rate * 100:5.1f}%")
        history.append({
            "step": 0,
            "tokens_seen": 0,
            "train_loss": v_loss,
            "val_loss": round(v_loss, 4),
            "val_ppl": round(v_ppl, 2),
            "illegal_rate": round(ill_rate, 4),
        })
        save_checkpoint(CHECKPOINTS_DIR / "ckpt_step_00000.pt", model, optimizer, 0, 0, v_loss, ill_rate, mcfg, tcfg)
        log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    train_iter = iter(train_loader)
    t_start = time.perf_counter()
    running_loss = 0.0
    log_steps = 0

    model.train()
    for step in range(start_step + 1, tcfg.max_steps + 1):
        lr = get_lr(step - 1, tcfg.warmup_steps, tcfg.max_steps, tcfg.lr, tcfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(tcfg.grad_accum_steps):
            try:
                xb, yb = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                xb, yb = next(train_iter)

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                _, loss, _ = model(xb, targets=yb)
                scaled_loss = loss / tcfg.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            step_loss += loss.item() / tcfg.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        tokens_seen += tokens_per_step
        running_loss += step_loss
        log_steps += 1

        if step % args.log_interval == 0:
            elapsed = time.perf_counter() - t_start
            tok_s = (log_steps * tokens_per_step) / max(elapsed, 1e-6)
            avg_train = running_loss / log_steps
            print(
                f"step {step:5d}/{tcfg.max_steps} | loss={avg_train:.4f} | "
                f"lr={lr:.2e} | {tok_s:7.0f} tok/s | tokens={tokens_seen / 1e6:.2f}M"
            )
            running_loss = 0.0
            log_steps = 0
            t_start = time.perf_counter()

        if step % tcfg.eval_interval == 0 or step == tcfg.max_steps:
            v_loss, v_ppl, ill_rate = evaluate_model(model, val_loader, probes, tokenizer, device, tcfg.eval_batches)
            print(
                f"---> [EVAL Step {step:5d}] val_loss={v_loss:.4f} | "
                f"val_ppl={v_ppl:7.2f} | illegal_rate={ill_rate * 100:5.1f}%"
            )
            history.append({
                "step": step,
                "tokens_seen": tokens_seen,
                "train_loss": round(step_loss, 4),
                "val_loss": round(v_loss, 4),
                "val_ppl": round(v_ppl, 2),
                "illegal_rate": round(ill_rate, 4),
            })
            log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                save_checkpoint(
                    CHECKPOINTS_DIR / "best.pt",
                    model, optimizer, step, tokens_seen, v_loss, ill_rate, mcfg, tcfg,
                )

            if step % tcfg.save_interval == 0 or step == tcfg.max_steps:
                save_checkpoint(
                    CHECKPOINTS_DIR / f"ckpt_step_{step:05d}.pt",
                    model, optimizer, step, tokens_seen, v_loss, ill_rate, mcfg, tcfg,
                )

    print(f"\nTraining complete. Best val_loss={best_val_loss:.4f} (ppl={math.exp(best_val_loss):.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train scratch ChessTransformer in mixed precision.")
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum_steps)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--warmup-steps", type=int, default=TrainConfig.warmup_steps)
    parser.add_argument("--eval-interval", type=int, default=TrainConfig.eval_interval)
    parser.add_argument("--save-interval", type=int, default=TrainConfig.save_interval)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--eval-probes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()