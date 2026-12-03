import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import chess
import chess.engine
import numpy as np
import torch

from src.config import ASSETS_DIR, CHECKPOINTS_DIR, DATA_PROCESSED_DIR, STOCKFISH_PATH
from src.generate import load_checkpoint
from src.model import ChessTransformer
from src.tokenizer import UCITokenizer
from src.train import extract_val_board_probes

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

PLY_BUCKETS = [
    ("0-10", 0, 10),
    ("11-20", 11, 20),
    ("21-40", 21, 40),
    ("41-60", 41, 60),
    ("61-100", 61, 100),
]


def board_material_imbalance(board: chess.Board) -> int:
    w = sum(PIECE_VALUES[pt] * len(board.pieces(pt, chess.WHITE)) for pt in PIECE_VALUES)
    b = sum(PIECE_VALUES[pt] * len(board.pieces(pt, chess.BLACK)) for pt in PIECE_VALUES)
    return abs(w - b)


def wilson_ci_95(score_frac: float, n: int) -> str:
    """95% Wilson score interval for match score proportion."""
    if n <= 0:
        return "N/A"
    z = 1.96
    denom = 1.0 + z * z / n
    center = (score_frac + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((score_frac * (1.0 - score_frac) + z * z / (4.0 * n)) / n) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return f"[{lo:.1f}%, {hi:.1f}%]"


# ---------------------------------------------------------------------------
# Experiment 1: Statistical Baselines (Unigram & Bigram) vs. Transformer
# ---------------------------------------------------------------------------
def run_statistical_baseline_legality(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    device: torch.device,
    n_probes: int = 1000,
) -> List[Dict[str, float | str]]:
    train_tokens = np.memmap(DATA_PROCESSED_DIR / "train.bin", dtype=np.uint16, mode="r")
    vocab_size = tokenizer.vocab_size
    special_ids = {
        tokenizer.pad_id,
        tokenizer.bos_id,
        tokenizer.eos_id,
        tokenizer.w_win_id,
        tokenizer.b_win_id,
        tokenizer.draw_id,
    }

    # Unigram top-5 move tokens (excluding special markers)
    uni_counts = np.bincount(train_tokens, minlength=vocab_size)
    for sid in special_ids:
        uni_counts[sid] = 0
    uni_top5 = np.argsort(-uni_counts)[:5].tolist()

    # Bigram conditional top-5: P(next_token | prev_token)
    prev_t = train_tokens[:-1].astype(np.int64)
    next_t = train_tokens[1:].astype(np.int64)
    pair_keys = prev_t * vocab_size + next_t
    unique_pairs, pair_counts = np.unique(pair_keys, return_counts=True)

    bigram_lists: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for key, cnt in zip(unique_pairs.tolist(), pair_counts.tolist()):
        p_id = key // vocab_size
        n_id = key % vocab_size
        if n_id not in special_ids:
            bigram_lists[p_id].append((cnt, n_id))

    bigram_top5: Dict[int, List[int]] = {}
    for p_id, lst in bigram_lists.items():
        lst.sort(reverse=True)
        bigram_top5[p_id] = [nid for _, nid in lst[:5]]

    probes = extract_val_board_probes(DATA_PROCESSED_DIR / "val.bin", tokenizer, n_probes=n_probes, seed=123)

    stats = {
        "Unigram Baseline": {"top1": 0, "top5": 0},
        "Bigram Baseline": {"top1": 0, "top5": 0},
        "ChessTransformer (15.7M)": {"top1": 0, "top5": 0},
    }

    with torch.inference_mode():
        for prefix, board in probes:
            legal_uci = {m.uci() for m in board.legal_moves}

            # Unigram
            if tokenizer.id_to_token[uni_top5[0]] in legal_uci:
                stats["Unigram Baseline"]["top1"] += 1
            if any(tokenizer.id_to_token[tid] in legal_uci for tid in uni_top5):
                stats["Unigram Baseline"]["top5"] += 1

            # Bigram (fallback to unigram if unseen prev token)
            bg_preds = bigram_top5.get(prefix[-1], uni_top5)
            if tokenizer.id_to_token[bg_preds[0]] in legal_uci:
                stats["Bigram Baseline"]["top1"] += 1
            if any(tokenizer.id_to_token[tid] in legal_uci for tid in bg_preds):
                stats["Bigram Baseline"]["top5"] += 1

            # Transformer
            inp = torch.tensor([prefix], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits, _, _ = model(inp)
            tf_top5 = torch.topk(logits[0, -1], k=5).indices.tolist()
            if tokenizer.id_to_token[tf_top5[0]] in legal_uci:
                stats["ChessTransformer (15.7M)"]["top1"] += 1
            if any(tokenizer.id_to_token[tid] in legal_uci for tid in tf_top5):
                stats["ChessTransformer (15.7M)"]["top5"] += 1

    n = max(1, len(probes))
    rows = []
    for name, c in stats.items():
        rows.append(
            {
                "model": name,
                "probes": len(probes),
                "top1_legal_pct": round(100.0 * c["top1"] / n, 2),
                "top5_legal_pct": round(100.0 * c["top5"] / n, 2),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Shared Move Selection Helper (Deterministic per-game RNG)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def select_move(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    history_ids: List[int],
    board: chess.Board,
    device: torch.device,
    temperature: float,
    constrain_legal: bool,
    gen: torch.Generator,
) -> Tuple[Optional[chess.Move], bool, bool]:
    """Returns (chosen_move_or_None, was_top1_raw_legal, was_sampled_raw_legal)."""
    ctx = history_ids[-model.cfg.context_len :]
    inp = torch.tensor([ctx], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits, _, _ = model(inp)
    last_logits = logits[0, -1].float()

    legal_uci = {m.uci(): m for m in board.legal_moves}
    top1_tok = tokenizer.id_to_token[int(torch.argmax(last_logits).item())]
    top1_raw_legal = top1_tok in legal_uci

    if temperature <= 0.0:
        sampled_raw_tok = top1_tok
    else:
        probs_all = torch.softmax(last_logits / temperature, dim=-1)
        sampled_id = int(torch.multinomial(probs_all, num_samples=1, generator=gen).item())
        sampled_raw_tok = tokenizer.id_to_token[sampled_id]
    sampled_raw_legal = sampled_raw_tok in legal_uci

    if not constrain_legal:
        return legal_uci.get(sampled_raw_tok, None), top1_raw_legal, sampled_raw_legal

    legal_ids = [tokenizer.token_to_id[u] for u in legal_uci]
    legal_scores = last_logits[legal_ids]
    if temperature <= 0.0:
        best_idx = int(torch.argmax(legal_scores).item())
    else:
        probs_leg = torch.softmax(legal_scores / temperature, dim=-1)
        best_idx = int(torch.multinomial(probs_leg, num_samples=1, generator=gen).item())

    chosen_uci = tokenizer.id_to_token[legal_ids[best_idx]]
    return legal_uci[chosen_uci], top1_raw_legal, sampled_raw_legal


# ---------------------------------------------------------------------------
# Experiment 2: 2x2 Controlled Ablation (Temperature x Legal Masking)
# ---------------------------------------------------------------------------
def run_2x2_controlled_ablation(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    device: torch.device,
    n_games: int = 40,
    max_plies: int = 120,
) -> List[Dict[str, float | int | str]]:
    configs = [
        ("A: Greedy (temp=0.0), Unconstrained", 0.0, False),
        ("B: Sample (temp=0.2), Unconstrained", 0.2, False),
        ("C: Greedy (temp=0.0), Legal-Masked", 0.0, True),
        ("D: Sample (temp=0.2), Legal-Masked", 0.2, True),
    ]
    rows = []

    for label, temp, mask_on in configs:
        wins = draws = losses = forfeits = 0
        total_turns = 0
        top1_legal = 0
        sampled_legal = 0
        total_plies = 0

        for g in range(n_games):
            # Identical opponent seed & color assignment across A, B, C, D
            opp_rng = random.Random(10_000 + g)
            torch_gen = torch.Generator(device=device).manual_seed(20_000 + g)

            model_is_white = (g % 2 == 0)
            board = chess.Board()
            cond_id = tokenizer.w_win_id if model_is_white else tokenizer.b_win_id
            history_ids = [tokenizer.bos_id, cond_id]
            forfeited = False

            for _ in range(max_plies):
                if board.is_game_over():
                    break
                if (board.turn == chess.WHITE) == model_is_white:
                    mv, t1_ok, smp_ok = select_move(
                        model, tokenizer, history_ids, board, device, temp, mask_on, torch_gen
                    )
                    if temp == 0.0:
                        assert t1_ok == smp_ok, "Greedy argmax legality must equal chosen legality"
                    total_turns += 1
                    top1_legal += int(t1_ok)
                    sampled_legal += int(smp_ok)
                    if mv is None:
                        forfeited = True
                        break
                else:
                    mv = opp_rng.choice(list(board.legal_moves))

                board.push(mv)
                history_ids.append(tokenizer.token_to_id[mv.uci()])
                total_plies += 1

            if forfeited:
                forfeits += 1
                losses += 1
            else:
                outcome = board.outcome()
                if outcome is None or outcome.winner is None:
                    draws += 1
                elif (outcome.winner == chess.WHITE) == model_is_white:
                    wins += 1
                else:
                    losses += 1

        score_frac = (wins + 0.5 * draws) / max(1, n_games)
        rows.append(
            {
                "config": label,
                "games": n_games,
                "w_d_l": f"{wins}/{draws}/{losses}",
                "forfeits": forfeits,
                "score_pct": round(100.0 * score_frac, 1),
                "ci_95": wilson_ci_95(score_frac, n_games),
                "raw_top1_legal_pct": round(100.0 * top1_legal / max(1, total_turns), 2),
                "raw_chosen_legal_pct": round(100.0 * sampled_legal / max(1, total_turns), 2),
                "avg_plies": round(total_plies / max(1, n_games), 1),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: Legality vs. Generation Length + Board Context & Train Novelty
# ---------------------------------------------------------------------------
def check_prefixes_in_train_bin(
    queried_prefixes: Set[Tuple[int, ...]],
    bos_id: int,
    eos_id: int,
) -> Set[Tuple[int, ...]]:
    """Checks exact move-sequence prefixes against train.bin in one low-RAM pass."""
    if not queried_prefixes:
        return set()

    # Keep all strict sub-prefixes so we can prune early per game
    active_subprefixes: Set[Tuple[int, ...]] = set()
    max_len = 0
    for pref in queried_prefixes:
        if len(pref) > max_len:
            max_len = len(pref)
        for k in range(1, len(pref) + 1):
            active_subprefixes.add(pref[:k])

    train_tokens = np.memmap(DATA_PROCESSED_DIR / "train.bin", dtype=np.uint16, mode="r")
    bos_positions = np.where(train_tokens == bos_id)[0]

    found: Set[Tuple[int, ...]] = set()
    n_tok = len(train_tokens)
    for pos in bos_positions:
        start = int(pos) + 2  # skip <BOS> and <RESULT>
        if start >= n_tok:
            continue
        end = min(start + max_len, n_tok)
        game_slice = train_tokens[start:end].tolist()
        cur: List[int] = []
        for tid in game_slice:
            if tid == eos_id or tid == bos_id:
                break
            cur.append(tid)
            tup = tuple(cur)
            if tup not in active_subprefixes:
                break
            if tup in queried_prefixes:
                found.add(tup)
    return found


def extract_distinct_openings(
    tokenizer: UCITokenizer,
    n_openings: int,
    opening_plies: int = 4,
    seed: int = 99,
) -> List[List[int]]:
    """Extracts distinct legal opening move-id prefixes from val.bin for diverse greedy self-play."""
    val_probes = extract_val_board_probes(
        DATA_PROCESSED_DIR / "val.bin", tokenizer, n_probes=n_openings * 12, seed=seed
    )
    openings: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()

    for pref, _ in val_probes:
        # pref starts with [<BOS>, <RESULT>, m1, m2, ...]
        if len(pref) < 2 + opening_plies:
            continue
        op = tuple(pref[2 : 2 + opening_plies])
        if op in seen:
            continue

        # Verify all opening tokens are legal from a fresh board
        tmp_board = chess.Board()
        valid = True
        for tid in op:
            try:
                mv = chess.Move.from_uci(tokenizer.id_to_token[tid])
            except ValueError:
                valid = False
                break
            if mv not in tmp_board.legal_moves:
                valid = False
                break
            tmp_board.push(mv)

        if valid:
            seen.add(op)
            openings.append(list(op))
            if len(openings) >= n_openings:
                break

    return openings


def run_legality_vs_length(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    device: torch.device,
    n_games: int = 30,
    max_plies: int = 100,
) -> Dict[str, List[Dict[str, float | int | str]]]:
    regimes = ["Self-Play (4-ply val openings)", "vs. Random", "vs. Stockfish (Skill 0, d=1)"]
    records_by_regime: Dict[str, List[dict]] = {r: [] for r in regimes}
    all_prefixes: Set[Tuple[int, ...]] = set()

    self_play_openings = extract_distinct_openings(tokenizer, n_openings=n_games, opening_plies=4, seed=99)

    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    engine.configure({"Skill Level": 0})

    try:
        for regime in regimes:
            is_self_play = regime.startswith("Self-Play")
            for g in range(n_games):
                opp_rng = random.Random(30_000 + g)
                torch_gen = torch.Generator(device=device).manual_seed(40_000 + g)
                model_is_white = (g % 2 == 0)
                board = chess.Board()

                cond_id = tokenizer.w_win_id if (is_self_play or model_is_white) else tokenizer.b_win_id
                history_ids = [tokenizer.bos_id, cond_id]
                move_ids: List[int] = []

                start_ply = 0
                if is_self_play and g < len(self_play_openings):
                    for tid in self_play_openings[g]:
                        mv_op = chess.Move.from_uci(tokenizer.id_to_token[tid])
                        board.push(mv_op)
                        history_ids.append(tid)
                        move_ids.append(tid)
                    start_ply = len(self_play_openings[g])

                for ply in range(start_ply, max_plies):
                    if board.is_game_over():
                        break
                    is_model_turn = is_self_play or ((board.turn == chess.WHITE) == model_is_white)

                    if is_model_turn:
                        mv, top1_ok, _ = select_move(
                            model,
                            tokenizer,
                            history_ids,
                            board,
                            device,
                            temperature=0.0,
                            constrain_legal=True,
                            gen=torch_gen,
                        )
                        assert mv is not None
                        pref_tup = tuple(move_ids)
                        if len(pref_tup) > 0:
                            all_prefixes.add(pref_tup)
                        records_by_regime[regime].append(
                            {
                                "ply": ply,
                                "top1_ok": int(top1_ok),
                                "pieces": len(board.piece_map()),
                                "mat_imbalance": board_material_imbalance(board),
                                "prefix": pref_tup,
                            }
                        )
                    else:
                        if regime == "vs. Random":
                            mv = opp_rng.choice(list(board.legal_moves))
                        else:
                            mv = engine.play(board, chess.engine.Limit(depth=1, time=0.01)).move

                    board.push(mv)
                    tid = tokenizer.token_to_id[mv.uci()]
                    history_ids.append(tid)
                    move_ids.append(tid)
    finally:
        engine.quit()

    seen_in_train = check_prefixes_in_train_bin(all_prefixes, tokenizer.bos_id, tokenizer.eos_id)

    summary: Dict[str, List[Dict[str, float | int | str]]] = {}
    for regime, recs in records_by_regime.items():
        bucket_rows = []
        for bname, lo, hi in PLY_BUCKETS:
            sub = [r for r in recs if lo <= r["ply"] <= hi]
            if not sub:
                continue
            n = len(sub)
            in_train_cnt = sum(1 for r in sub if (len(r["prefix"]) == 0 or r["prefix"] in seen_in_train))
            bucket_rows.append(
                {
                    "ply_bucket": bname,
                    "samples": n,
                    "raw_top1_legal_pct": round(100.0 * sum(r["top1_ok"] for r in sub) / n, 2),
                    "avg_pieces": round(sum(r["pieces"] for r in sub) / n, 1),
                    "avg_mat_imb": round(sum(r["mat_imbalance"] for r in sub) / n, 1),
                    "in_train_pct": round(100.0 * in_train_cnt / n, 1),
                }
            )
        summary[regime] = bucket_rows
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run assessor diagnostic experiments for ChessTransformer.")
    parser.add_argument("--probes", type=int, default=1000)
    parser.add_argument("--ablation-games", type=int, default=40)
    parser.add_argument("--length-games", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(CHECKPOINTS_DIR / "best.pt", device=device)
    tokenizer = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")
    print(f"Loaded best.pt (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}) on {device}\n")

    # 1. Statistical Baselines vs. Transformer
    baseline_rows = run_statistical_baseline_legality(model, tokenizer, device, n_probes=args.probes)
    print("### 1. Statistical Baselines vs. Transformer Legality (1,000 Unseen val.bin Probes)")
    print("| Model | Probes | Top-1 Legal % | Top-5 Contains Legal % |")
    print("| :--- | :---: | :---: | :---: |")
    for r in baseline_rows:
        print(f"| **{r['model']}** | {r['probes']} | {r['top1_legal_pct']:.2f}% | {r['top5_legal_pct']:.2f}% |")

    # 2. 2x2 Controlled Ablation
    ablation_rows = run_2x2_controlled_ablation(model, tokenizer, device, n_games=args.ablation_games)
    print(f"\n### 2. Controlled 2x2 Ablation: Temperature x Legal Masking ({args.ablation_games} Seed-Matched Games vs. Random)")
    print("| Configuration | W / D / L | Forfeits | Score % | 95% Wilson CI | Raw Top-1 Legal % | Raw Chosen Legal % | Avg Plies |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in ablation_rows:
        print(
            f"| **{r['config']}** | {r['w_d_l']} | {r['forfeits']}/{r['games']} | "
            f"{r['score_pct']:.1f}% | {r['ci_95']} | {r['raw_top1_legal_pct']:.2f}% | "
            f"{r['raw_chosen_legal_pct']:.2f}% | {r['avg_plies']:.1f} |"
        )

    # 3. Legality vs. Generation Length
    length_summary = run_legality_vs_length(model, tokenizer, device, n_games=args.length_games)
    print(f"\n### 3. Raw Top-1 Legality vs. Generation Length ({args.length_games} Games/Regime, Greedy temp=0.0)")
    for regime, rows in length_summary.items():
        print(f"\n**{regime}**")
        print("| Ply Bucket | Turns | Raw Top-1 Legal % | Avg Pieces | Avg |Mat Imb| | Exact Prefix in Train % |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            print(
                f"| {r['ply_bucket']} | {r['samples']} | {r['raw_top1_legal_pct']:.2f}% | "
                f"{r['avg_pieces']:.1f} | {r['avg_mat_imb']:.1f} | {r['in_train_pct']:.1f}% |"
            )

    out_path = ASSETS_DIR / "diagnostics_report.json"
    out_path.write_text(
        json.dumps(
            {
                "step": ckpt["step"],
                "statistical_baselines": baseline_rows,
                "controlled_2x2": ablation_rows,
                "legality_vs_length": length_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full diagnostics JSON to {out_path}")


if __name__ == "__main__":
    main()