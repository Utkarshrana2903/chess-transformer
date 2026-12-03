import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import chess
import torch

from src.config import CHECKPOINTS_DIR, DATA_PROCESSED_DIR
from src.generate import load_checkpoint
from src.tokenizer import UCITokenizer

PIECE_VALUES: Dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


@dataclass
class PieceLossEvent:
    game_idx: int
    ply: int
    move_number: int
    color: str
    move_uci: str
    move_san: str
    captured_by_san: str
    lost_piece: str
    square: str
    net_material_drop: int
    reason: str


def board_material(board: chess.Board, color: chess.Color) -> int:
    return sum(
        PIECE_VALUES[pt]
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        for _ in board.pieces(pt, color)
    )


def material_balance(board: chess.Board, color: chess.Color) -> int:
    return board_material(board, color) - board_material(board, not color)


@torch.inference_mode()
def choose_move(
    model,
    tokenizer: UCITokenizer,
    history_ids: List[int],
    board: chess.Board,
    device: torch.device,
    temperature: float = 0.2,
    constrain_legal: bool = True,
) -> tuple[chess.Move | None, str, bool]:
    ctx = history_ids[-model.cfg.context_len :]
    inp = torch.tensor([ctx], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        logits, _, _ = model(inp)
    scores = logits[0, -1].float()

    legal_moves = list(board.legal_moves)
    legal_map = {m.uci(): m for m in legal_moves}

    top1_id = int(torch.argmax(scores).item())
    top1_tok = tokenizer.id_to_token[top1_id]
    was_legal = top1_tok in legal_map

    if not constrain_legal:
        try:
            mv = chess.Move.from_uci(top1_tok)
            if mv in legal_map:
                return mv, f"{top1_tok} (raw legal)", True
        except ValueError:
            pass
        return None, f"{top1_tok} (ILLEGAL raw prediction)", False

    legal_ids = [tokenizer.token_to_id[u] for u in legal_map]
    legal_scores = scores[legal_ids]
    if temperature <= 0.0:
        pick_idx = int(torch.argmax(legal_scores).item())
    else:
        probs = torch.softmax(legal_scores / temperature, dim=-1)
        pick_idx = int(torch.multinomial(probs, num_samples=1).item())

    chosen_uci = tokenizer.id_to_token[legal_ids[pick_idx]]
    tag = "legal" if was_legal else f"raw '{top1_tok}' masked -> legal"
    return legal_map[chosen_uci], f"{chosen_uci} ({tag})", was_legal


def run_self_play_game(
    model,
    tokenizer: UCITokenizer,
    device: torch.device,
    game_idx: int,
    temperature: float = 0.2,
    max_plies: int = 160,
) -> dict:
    board = chess.Board()
    history_ids = [tokenizer.bos_id, tokenizer.w_win_id]
    move_log: List[str] = []
    piece_losses: List[PieceLossEvent] = []
    raw_legal_count = 0
    model_turns = 0

    prev_move_info: Optional[dict] = None
    pending_check: Optional[dict] = None

    def resolve_pending() -> None:
        nonlocal pending_check
        if pending_check is None:
            return
        victim_color = pending_check["victim_color"]
        net_drop = pending_check["balance_before"] - material_balance(board, victim_color)
        if net_drop >= 3:
            piece_losses.append(
                PieceLossEvent(
                    game_idx=game_idx,
                    ply=pending_check["blunder_ply"],
                    move_number=(pending_check["blunder_ply"] + 1) // 2,
                    color="White" if victim_color == chess.WHITE else "Black",
                    move_uci=pending_check["blunder_uci"],
                    move_san=pending_check["blunder_san"],
                    captured_by_san=pending_check["captured_by_san"],
                    lost_piece=pending_check["lost_piece"],
                    square=pending_check["square"],
                    net_material_drop=net_drop,
                    reason=f"lost_{pending_check['lost_piece']}_net_-{net_drop}",
                )
            )
        pending_check = None

    for ply in range(1, max_plies + 1):
        if board.is_game_over():
            break

        mover_color = board.turn
        color_name = "White" if mover_color == chess.WHITE else "Black"
        bal_before = material_balance(board, mover_color)

        move, _, was_legal = choose_move(
            model,
            tokenizer,
            history_ids,
            board,
            device=device,
            temperature=temperature,
            constrain_legal=True,
        )
        assert move is not None
        model_turns += 1
        if was_legal:
            raw_legal_count += 1

        captured_piece = board.piece_at(move.to_square)
        san = board.san(move)
        uci = move.uci()
        move_log.append(f"{ply}. {color_name[0]}:{san} ({uci})")
        board.push(move)
        history_ids.append(tokenizer.token_to_id[uci])

        # 1. Resolve any capture from the previous ply now that the victim has replied
        resolve_pending()

        # 2. If this move captured a minor/major piece, stage a check for the victim's reply
        if (
            captured_piece is not None
            and captured_piece.color != mover_color
            and PIECE_VALUES.get(captured_piece.piece_type, 0) >= 3
            and prev_move_info is not None
        ):
            pending_check = {
                "victim_color": prev_move_info["color"],
                "blunder_ply": prev_move_info["ply"],
                "blunder_san": prev_move_info["san"],
                "blunder_uci": prev_move_info["uci"],
                "balance_before": prev_move_info["balance_before"],
                "captured_by_san": san,
                "lost_piece": chess.piece_name(captured_piece.piece_type),
                "square": chess.square_name(move.to_square),
            }

        prev_move_info = {
            "ply": ply,
            "color": mover_color,
            "san": san,
            "uci": uci,
            "balance_before": bal_before,
        }

    # Resolve if the game ended immediately on a capturing move
    resolve_pending()

    return {
        "game_idx": game_idx,
        "result": board.result() if board.is_game_over() else f"truncated@{max_plies}",
        "plies": len(move_log),
        "raw_legal_pct": round(100.0 * raw_legal_count / max(1, model_turns), 2),
        "moves": move_log,
        "piece_losses": [asdict(e) for e in piece_losses],
    }


def format_readme_snippet(games: List[dict]) -> str:
    total_games = len(games)
    avg_plies = sum(g["plies"] for g in games) / max(1, total_games)
    avg_legal = sum(g["raw_legal_pct"] for g in games) / max(1, total_games)
    all_losses = [ev for g in games for ev in g["piece_losses"]]

    by_piece: Dict[str, int] = {}
    for ev in all_losses:
        by_piece[ev["lost_piece"]] = by_piece.get(ev["lost_piece"], 0) + 1

    piece_breakdown = (
        ", ".join(f"{k}: {v}" for k, v in sorted(by_piece.items(), key=lambda x: -x[1]))
        or "none"
    )
    results_summary: Dict[str, int] = {}
    for g in games:
        results_summary[g["result"]] = results_summary.get(g["result"], 0) + 1

    lines = [
        "### Self-Play Diagnostic Summary",
        "",
        f"- **Self-Play Games:** {total_games} | **Avg Length:** {avg_plies:.1f} plies | **Avg Raw Legal Moves:** {avg_legal:.2f}%",
        f"- **Outcomes:** {results_summary}",
        f"- **Uncompensated Piece Losses (Net >= 3 pts):** {len(all_losses)} ({piece_breakdown})",
        "",
        "| Game | Ply | Side | Blunder Move | Reply | Lost Piece | Sq | Net Drop |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ev in all_losses[:15]:
        lines.append(
            f"| {ev['game_idx']} | {ev['ply']} | {ev['color']} | {ev['move_san']} (`{ev['move_uci']}`) "
            f"| {ev['captured_by_san']} | {ev['lost_piece']} | {ev['square']} | -{ev['net_material_drop']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play chess against your scratch-trained Transformer or run self-play."
    )
    parser.add_argument("--color", choices=["white", "black"], default="white")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument(
        "--purist",
        action="store_true",
        help="Do not mask illegal moves; stop if model outputs an illegal move",
    )
    parser.add_argument(
        "--self-play",
        action="store_true",
        help="Have the model play against itself and log piece-loss moves",
    )
    parser.add_argument("--games", type=int, default=5, help="Number of self-play games")
    parser.add_argument(
        "--max-plies", type=int, default=160, help="Max half-moves per self-play game"
    )
    parser.add_argument(
        "--report-out", type=Path, default=Path("assets/self_play_report.json")
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(CHECKPOINTS_DIR / "best.pt", device=device)
    tokenizer = UCITokenizer.load(DATA_PROCESSED_DIR / "vocab.json")

    if args.self_play:
        results = [
            run_self_play_game(
                model,
                tokenizer,
                device=device,
                game_idx=i + 1,
                temperature=args.temperature,
                max_plies=args.max_plies,
            )
            for i in range(args.games)
        ]
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

        for g in results:
            print(
                f"\n=== Self-Play Game {g['game_idx']} | Result: {g['result']} | "
                f"Plies: {g['plies']} | Raw Legal: {g['raw_legal_pct']}% ==="
            )
            print("Moves:", " ".join(g["moves"]))
            if g["piece_losses"]:
                for ev in g["piece_losses"]:
                    print(
                        f"  [BLUNDER] ply {ev['ply']} ({ev['color']}): played {ev['move_san']} ({ev['move_uci']}) "
                        f"-> {ev['captured_by_san']} won {ev['lost_piece']} on {ev['square']} (net -{ev['net_material_drop']})"
                    )
            else:
                print("  [BLUNDER] None detected")

        print("\n" + format_readme_snippet(results))
        print(f"\nSaved full history & piece-loss log to {args.report_out}")
        return

    user_is_white = args.color == "white"
    model_is_white = not user_is_white
    cond_id = tokenizer.w_win_id if model_is_white else tokenizer.b_win_id
    history_ids = [tokenizer.bos_id, cond_id]
    board = chess.Board()

    print(
        f"Loaded best.pt (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}) on {device}"
    )
    print(
        f"You are {'White' if user_is_white else 'Black'} | Model is {'White' if model_is_white else 'Black'}"
    )
    print("Enter moves in UCI format (e.g. e2e4, g1f3, e1g1) or 'quit'.\n")

    while not board.is_game_over():
        print(board)
        print()

        if (board.turn == chess.WHITE) == user_is_white:
            while True:
                raw = input("Your move (UCI): ").strip().lower()
                if raw in {"quit", "exit"}:
                    return
                try:
                    move = chess.Move.from_uci(raw)
                    if move in board.legal_moves:
                        break
                except ValueError:
                    pass
                print("Illegal or invalid UCI format. Try again.")

            board.push(move)
            history_ids.append(tokenizer.token_to_id[move.uci()])
        else:
            move, info, _ = choose_move(
                model,
                tokenizer,
                history_ids,
                board,
                device=device,
                temperature=args.temperature,
                constrain_legal=not args.purist,
            )
            print(f"Model plays: {info}")
            if move is None:
                print("Game ended due to raw illegal move in --purist mode.")
                return
            board.push(move)
            history_ids.append(tokenizer.token_to_id[move.uci()])

    print("\nFinal Board:")
    print(board)
    print("Result:", board.result())


if __name__ == "__main__":
    main()