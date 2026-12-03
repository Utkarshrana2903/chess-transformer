import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import chess.engine
import torch

from src.config import ASSETS_DIR, CHECKPOINTS_DIR, DATA_PROCESSED_DIR, STOCKFISH_PATH
from src.generate import load_checkpoint
from src.model import ChessTransformer
from src.tokenizer import UCITokenizer
from src.train import extract_val_board_probes


@torch.inference_mode()
def audit_legality_probes(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    device: torch.device,
    n_probes: int = 1000,
) -> Dict[str, float]:
    probes = extract_val_board_probes(DATA_PROCESSED_DIR / "val.bin", tokenizer, n_probes=n_probes, seed=123)
    legal_top1 = 0
    legal_top5 = 0

    for prefix, board in probes:
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _, _ = model(inp)
        top5_ids = torch.topk(logits[0, -1], k=5).indices.tolist()

        legal_uci = {m.uci() for m in board.legal_moves}
        if tokenizer.id_to_token[top5_ids[0]] in legal_uci:
            legal_top1 += 1
        if any(tokenizer.id_to_token[tid] in legal_uci for tid in top5_ids):
            legal_top5 += 1

    n = max(1, len(probes))
    return {
        "n_probes": len(probes),
        "top1_legal_pct": round(100.0 * legal_top1 / n, 2),
        "top1_illegal_pct": round(100.0 * (1.0 - legal_top1 / n), 2),
        "top5_legal_pct": round(100.0 * legal_top5 / n, 2),
    }


@torch.inference_mode()
def select_model_move(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    history_ids: List[int],
    board: chess.Board,
    device: torch.device,
    temperature: float = 0.0,
    constrain_legal: bool = True,
) -> Tuple[Optional[chess.Move], bool]:
    """Returns (chosen_move_or_None_if_illegal_unconstrained, was_top1_raw_legal)."""
    ctx = history_ids[-model.cfg.context_len :]
    inp = torch.tensor([ctx], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits, _, _ = model(inp)
    last_logits = logits[0, -1].float()

    legal_moves = list(board.legal_moves)
    legal_uci = {m.uci(): m for m in legal_moves}

    top1_tok = tokenizer.id_to_token[int(torch.argmax(last_logits).item())]
    raw_legal = top1_tok in legal_uci

    if not constrain_legal:
        if temperature <= 0.0:
            chosen_tok = top1_tok
        else:
            probs = torch.softmax(last_logits / temperature, dim=-1)
            chosen_tok = tokenizer.id_to_token[int(torch.multinomial(probs, num_samples=1).item())]
        return legal_uci.get(chosen_tok, None), raw_legal

    legal_ids = [tokenizer.token_to_id[u] for u in legal_uci]
    legal_scores = last_logits[legal_ids]
    if temperature <= 0.0:
        best_idx = int(torch.argmax(legal_scores).item())
    else:
        probs = torch.softmax(legal_scores / temperature, dim=-1)
        best_idx = int(torch.multinomial(probs, num_samples=1).item())

    chosen_uci = tokenizer.id_to_token[legal_ids[best_idx]]
    return legal_uci[chosen_uci], raw_legal


def build_prompt_prefix(tokenizer: UCITokenizer, conditioning: str, model_is_white: bool) -> List[int]:
    if conditioning == "favorable":
        return [tokenizer.bos_id, tokenizer.w_win_id if model_is_white else tokenizer.b_win_id]
    if conditioning == "draw":
        return [tokenizer.bos_id, tokenizer.draw_id]
    if conditioning == "unconditioned":
        return [tokenizer.bos_id]
    raise ValueError(f"Unknown conditioning mode: {conditioning}")


def play_match(
    model: ChessTransformer,
    tokenizer: UCITokenizer,
    device: torch.device,
    opponent: str,
    n_games: int = 50,
    temperature: float = 0.0,
    constrain_legal: bool = True,
    conditioning: str = "favorable",
    max_plies: int = 160,
    sf_limit: Optional[chess.engine.Limit] = None,
    sf_skill: Optional[int] = None,
) -> Dict[str, float | int | str]:
    rng = random.Random(42)
    engine = None
    if opponent.startswith("Stockfish"):
        engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH))
        if sf_skill is not None:
            engine.configure({"Skill Level": sf_skill})

    wins = draws = losses = illegal_forfeits = 0
    total_model_moves = 0
    raw_legal_moves = 0
    total_plies = 0

    try:
        for g in range(n_games):
            model_is_white = (g % 2 == 0)
            board = chess.Board()
            history_ids = build_prompt_prefix(tokenizer, conditioning, model_is_white)
            forfeited = False

            for _ in range(max_plies):
                if board.is_game_over():
                    break
                is_model_turn = (board.turn == chess.WHITE) == model_is_white

                if is_model_turn:
                    move, was_raw_legal = select_model_move(
                        model,
                        tokenizer,
                        history_ids,
                        board,
                        device,
                        temperature=temperature,
                        constrain_legal=constrain_legal,
                    )
                    total_model_moves += 1
                    if was_raw_legal:
                        raw_legal_moves += 1
                    if move is None:
                        forfeited = True
                        break
                else:
                    if opponent == "Random":
                        move = rng.choice(list(board.legal_moves))
                    else:
                        res = engine.play(board, sf_limit)
                        move = res.move

                board.push(move)
                history_ids.append(tokenizer.token_to_id[move.uci()])
                total_plies += 1

            if forfeited:
                illegal_forfeits += 1
                losses += 1
            else:
                outcome = board.outcome()
                if outcome is None or outcome.winner is None:
                    draws += 1
                elif (outcome.winner == chess.WHITE) == model_is_white:
                    wins += 1
                else:
                    losses += 1
    finally:
        if engine is not None:
            engine.quit()

    score = (wins + 0.5 * draws) / max(1, n_games)
    return {
        "opponent": opponent,
        "mode": "Constrained" if constrain_legal else "Unconstrained",
        "conditioning": conditioning,
        "games": n_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "illegal_forfeits": illegal_forfeits,
        "score_pct": round(100.0 * score, 1),
        "raw_legal_pct": round(100.0 * raw_legal_moves / max(1, total_model_moves), 2),
        "avg_plies": round(total_plies / max(1, n_games), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled chess evaluation for ChessTransformer.")
    parser.add_argument("--games", type=int, default=50, help="Color-swapped games per configuration")
    parser.add_argument("--probes", type=int, default=1000, help="Held-out val.bin board probes")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(CHECKPOINTS_DIR / "best.pt", device=device)
    tokenizer = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")

    print(f"Loaded checkpoints/best.pt (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f})")
    legality = audit_legality_probes(model, tokenizer, device, n_probes=args.probes)
    print(
        f"Validation Legality Audit ({legality['n_probes']} positions): "
        f"Top-1 Legal = {legality['top1_legal_pct']:.2f}% | Top-5 Legal = {legality['top5_legal_pct']:.2f}%"
    )

    # 1. Unconstrained vs. Constrained & Conditioning Ablation (Greedy temp=0.0)
    ablation_rows = [
        play_match(model, tokenizer, device, "Random", n_games=args.games, temperature=0.0, constrain_legal=False, conditioning="favorable"),
        play_match(model, tokenizer, device, "Random", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="unconditioned"),
        play_match(model, tokenizer, device, "Random", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="draw"),
        play_match(model, tokenizer, device, "Random", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable"),
    ]

    # 2. Multi-Strength Stockfish Ladder (Color-swapped, Constrained, Greedy temp=0.0, Favorable cond)
    sf_ladder = [
        play_match(model, tokenizer, device, "Stockfish (Skill 0, depth 1)", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable", sf_limit=chess.engine.Limit(depth=1), sf_skill=0),
        play_match(model, tokenizer, device, "Stockfish (Full, nodes=10)", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable", sf_limit=chess.engine.Limit(nodes=10)),
        play_match(model, tokenizer, device, "Stockfish (Full, nodes=100)", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable", sf_limit=chess.engine.Limit(nodes=100)),
        play_match(model, tokenizer, device, "Stockfish (Full, depth=1)", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable", sf_limit=chess.engine.Limit(depth=1)),
        play_match(model, tokenizer, device, "Stockfish (Full, depth=2)", n_games=args.games, temperature=0.0, constrain_legal=True, conditioning="favorable", sf_limit=chess.engine.Limit(depth=2)),
    ]

    out = {"step": ckpt["step"], "legality_audit": legality, "ablation": ablation_rows, "stockfish_ladder": sf_ladder}
    out_path = ASSETS_DIR / "chess_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n### 1. Generation Mode & Outcome-Conditioning Ablation (vs. Random, Greedy temp=0.0)")
    print("| Mode | Conditioning | W / D / L | Illegal Forfeits | Score % | Raw Legal % | Avg Plies |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in ablation_rows:
        print(
            f"| **{r['mode']}** | {r['conditioning']} | {r['wins']} / {r['draws']} / {r['losses']} | "
            f"{r['illegal_forfeits']}/{r['games']} | {r['score_pct']:.1f}% | {r['raw_legal_pct']:.2f}% | {r['avg_plies']:.1f} |"
        )

    print("\n### 2. Multi-Strength Stockfish Ladder (Color-Swapped, Legal-Constrained, Greedy temp=0.0)")
    print("| Opponent Setting | Games | W / D / L | Score % | Raw Legal % | Avg Plies |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in sf_ladder:
        print(
            f"| **{r['opponent']}** | {r['games']} | {r['wins']} / {r['draws']} / {r['losses']} | "
            f"{r['score_pct']:.1f}% | {r['raw_legal_pct']:.2f}% | {r['avg_plies']:.1f} |"
        )
    print(f"\nSaved JSON to {out_path}")


if __name__ == "__main__":
    main()