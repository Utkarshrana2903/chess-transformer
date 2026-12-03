import argparse
import json
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import chess
import chess.engine
import torch

from eval.eval_diagnostics import (
    board_material_imbalance,
    check_prefixes_in_train_bin,
    extract_distinct_openings,
    select_move,
)
from src.config import ASSETS_DIR, CHECKPOINTS_DIR, DATA_PROCESSED_DIR, STOCKFISH_PATH
from src.generate import load_checkpoint
from src.tokenizer import UCITokenizer

NON_PAWN_VALUES = {
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def classify_game_phase(board: chess.Board, ply: int) -> str:
    """Standard phase split: Opening (ply < 20), Middlegame (non-pawn mat >= 26), Endgame (< 26)."""
    if ply < 20:
        return "Opening"
    non_pawn_mat = sum(
        val * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
        for pt, val in NON_PAWN_VALUES.items()
    )
    return "Middlegame" if non_pawn_mat >= 26 else "Endgame"


def imbalance_bucket(imb: int) -> str:
    if imb <= 2:
        return "Balanced (0-2)"
    if imb <= 6:
        return "Moderate (3-6)"
    return "High (7+)"


def legal_count_bucket(n_legal: int) -> str:
    if n_legal <= 15:
        return "Low (1-15)"
    if n_legal <= 30:
        return "Medium (16-30)"
    if n_legal <= 45:
        return "High (31-45)"
    return "Very High (46+)"


def summarize_group(recs: List[dict]) -> Dict[str, float | int]:
    n = len(recs)
    return {
        "n": n,
        "raw_top1_legal_pct": round(100.0 * sum(r["raw_top1_legal"] for r in recs) / n, 2),
        "avg_ply": round(sum(r["ply"] for r in recs) / n, 1),
        "avg_legal_moves": round(sum(r["legal_moves"] for r in recs) / n, 1),
        "avg_mat_imb": round(sum(r["mat_imbalance"] for r in recs) / n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate position familiarity from game phase, imbalance, and branching.")
    parser.add_argument("--games", type=int, default=30, help="Games per regime")
    parser.add_argument("--max-plies", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(CHECKPOINTS_DIR / "best.pt", device=device)
    tokenizer = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")

    regimes = ["Self-Play", "vs. Random", "vs. Stockfish (Skill 0, d=1)"]
    openings = extract_distinct_openings(tokenizer, n_openings=args.games, opening_plies=4, seed=99)

    records: List[dict] = []
    all_prefixes: Set[Tuple[int, ...]] = set()

    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
    engine.configure({"Skill Level": 0})

    try:
        for regime in regimes:
            is_self_play = regime == "Self-Play"
            for g in range(args.games):
                opp_rng = random.Random(50_000 + g)
                torch_gen = torch.Generator(device=device).manual_seed(60_000 + g)
                model_is_white = (g % 2 == 0)
                board = chess.Board()

                cond_id = tokenizer.w_win_id if (is_self_play or model_is_white) else tokenizer.b_win_id
                history_ids = [tokenizer.bos_id, cond_id]
                move_ids: List[int] = []

                start_ply = 0
                if is_self_play and g < len(openings):
                    for tid in openings[g]:
                        board.push(chess.Move.from_uci(tokenizer.id_to_token[tid]))
                        history_ids.append(tid)
                        move_ids.append(tid)
                    start_ply = len(openings[g])

                for ply in range(start_ply, args.max_plies):
                    if board.is_game_over():
                        break
                    is_model_turn = is_self_play or ((board.turn == chess.WHITE) == model_is_white)

                    if is_model_turn:
                        mv, top1_ok, _ = select_move(
                            model, tokenizer, history_ids, board, device,
                            temperature=0.0, constrain_legal=True, gen=torch_gen,
                        )
                        assert mv is not None
                        pref_tup = tuple(move_ids)
                        if len(pref_tup) > 0:
                            all_prefixes.add(pref_tup)

                        records.append(
                            {
                                "regime": regime,
                                "ply": ply,
                                "legal_moves": board.legal_moves.count(),
                                "mat_imbalance": board_material_imbalance(board),
                                "phase": classify_game_phase(board, ply),
                                "prefix": pref_tup,
                                "raw_top1_legal": int(top1_ok),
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
    for r in records:
        r["in_train"] = (len(r["prefix"]) == 0) or (r["prefix"] in seen_in_train)
        del r["prefix"]  # drop tuple before JSON export

    print(f"Evaluated {len(records)} total model turns across {args.games} games/regime (step={ckpt['step']})\n")

    # Table 1: Game Phase x Exact Training-Prefix Match
    print("### 1. Game Phase x Exact Training-Prefix Familiarity")
    print("| Game Phase | Exact Prefix in Train? | Turns | Raw Top-1 Legal % | Avg Ply | Avg Legal Moves | Avg |Mat Imb| |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    t1_out = []
    for phase in ("Opening", "Middlegame", "Endgame"):
        for seen_flag in (True, False):
            sub = [r for r in records if r["phase"] == phase and r["in_train"] == seen_flag]
            if not sub:
                continue
            s = summarize_group(sub)
            label = "Seen in train" if seen_flag else "Unseen"
            t1_out.append({"phase": phase, "familiarity": label, **s})
            print(
                f"| **{phase}** | {label} | {s['n']} | {s['raw_top1_legal_pct']:.2f}% | "
                f"{s['avg_ply']:.1f} | {s['avg_legal_moves']:.1f} | {s['avg_mat_imb']:.1f} |"
            )

    # Table 2: Game Phase x Material Imbalance (Unseen positions only, to remove memorization)
    print("\n### 2. Game Phase x Material Imbalance (Unseen Prefixes Only)")
    print("| Game Phase | Material Imbalance | Turns | Raw Top-1 Legal % | Avg Ply | Avg Legal Moves |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    t2_out = []
    for phase in ("Opening", "Middlegame", "Endgame"):
        for imb_lbl in ("Balanced (0-2)", "Moderate (3-6)", "High (7+)"):
            sub = [
                r for r in records
                if (not r["in_train"]) and r["phase"] == phase and imbalance_bucket(r["mat_imbalance"]) == imb_lbl
            ]
            if not sub:
                continue
            s = summarize_group(sub)
            t2_out.append({"phase": phase, "imbalance": imb_lbl, **s})
            print(
                f"| **{phase}** | {imb_lbl} | {s['n']} | {s['raw_top1_legal_pct']:.2f}% | "
                f"{s['avg_ply']:.1f} | {s['avg_legal_moves']:.1f} |"
            )

    # Table 3: Branching Complexity (Number of Legal Moves) within Unseen Middlegame & Endgame
    print("\n### 3. Branching Complexity (Number of Legal Moves, Unseen Prefixes Only)")
    print("| Game Phase | Legal Moves Bucket | Turns | Raw Top-1 Legal % | Avg Ply | Avg |Mat Imb| |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    t3_out = []
    for phase in ("Middlegame", "Endgame"):
        for lc_lbl in ("Low (1-15)", "Medium (16-30)", "High (31-45)", "Very High (46+)"):
            sub = [
                r for r in records
                if (not r["in_train"]) and r["phase"] == phase and legal_count_bucket(r["legal_moves"]) == lc_lbl
            ]
            if not sub:
                continue
            s = summarize_group(sub)
            t3_out.append({"phase": phase, "legal_moves_bucket": lc_lbl, **s})
            print(
                f"| **{phase}** | {lc_lbl} | {s['n']} | {s['raw_top1_legal_pct']:.2f}% | "
                f"{s['avg_ply']:.1f} | {s['avg_mat_imb']:.1f} |"
            )

    out_path = ASSETS_DIR / "phase_familiarity_report.json"
    out_path.write_text(
        json.dumps(
            {
                "step": ckpt["step"],
                "total_turns": len(records),
                "phase_x_familiarity": t1_out,
                "phase_x_imbalance_unseen": t2_out,
                "phase_x_branching_unseen": t3_out,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved stratified diagnostics JSON to {out_path}")


if __name__ == "__main__":
    main()