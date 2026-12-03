import argparse
import io
import json
import re
from pathlib import Path
from typing import Iterator, Optional, Tuple

import chess.pgn
import numpy as np
import zstandard as zstd
from tqdm import tqdm

from src.config import DATA_PROCESSED_DIR
from src.tokenizer import RESULT_TO_TOKEN, UCITokenizer

WHITE_ELO_RE = re.compile(r'^\[WhiteElo "(\d+)"\]', re.MULTILINE)
BLACK_ELO_RE = re.compile(r'^\[BlackElo "(\d+)"\]', re.MULTILINE)
RESULT_RE = re.compile(r'^\[Result "([^"]+)"\]', re.MULTILINE)
VARIANT_RE = re.compile(r'^\[Variant "([^"]+)"\]', re.MULTILINE)


def iter_raw_pgn_games(text_stream: io.TextIOBase) -> Iterator[str]:
    """Yields raw PGN strings one game at a time without parsing moves."""
    lines: list[str] = []
    seen_moves = False

    for line in text_stream:
        stripped = line.strip()
        if not stripped:
            if seen_moves and lines:
                yield "".join(lines)
                lines = []
                seen_moves = False
            elif lines:
                lines.append(line)
            continue

        if stripped.startswith("["):
            if seen_moves and lines:
                yield "".join(lines)
                lines = [line]
                seen_moves = False
            else:
                lines.append(line)
        else:
            seen_moves = True
            lines.append(line)

    if seen_moves and lines:
        yield "".join(lines)


def passes_header_filter(raw_pgn: str, min_elo: int) -> Optional[str]:
    """Fast regex header check. Returns game result string if valid, else None."""
    var_m = VARIANT_RE.search(raw_pgn)
    if var_m and var_m.group(1) != "Standard":
        return None

    res_m = RESULT_RE.search(raw_pgn)
    if not res_m or res_m.group(1) not in RESULT_TO_TOKEN:
        return None

    w_m = WHITE_ELO_RE.search(raw_pgn)
    b_m = BLACK_ELO_RE.search(raw_pgn)
    if not w_m or not b_m:
        return None
    if int(w_m.group(1)) < min_elo or int(b_m.group(1)) < min_elo:
        return None

    return res_m.group(1)


def iter_local_pgn_candidates(path: Path, min_elo: int) -> Iterator[Tuple[bool, Optional[str], Optional[str]]]:
    """Yields (passed_filter, result, pgn_or_movetext) from a local .pgn or .pgn.zst file."""
    if path.suffix == ".zst":
        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
        handles = (text, reader, fh)
    else:
        text = open(path, "r", encoding="utf-8", errors="ignore")
        handles = (text,)

    try:
        for raw_pgn in iter_raw_pgn_games(text):
            res = passes_header_filter(raw_pgn, min_elo)
            yield (res is not None), res, raw_pgn
    finally:
        for h in handles:
            try:
                h.close()
            except Exception:
                pass


def iter_hf_candidates(year: int, month: int, min_elo: int) -> Iterator[Tuple[bool, Optional[str], Optional[str]]]:
    """Streams Lichess/standard-chess-games Parquet shards directly from Hugging Face."""
    from datasets import load_dataset

    data_file = f"data/year={year}/month={month:02d}/*.parquet"
    ds = load_dataset(
        "Lichess/standard-chess-games",
        data_files=data_file,
        split="train",
        streaming=True,
    )
    for row in ds:
        w_elo = row.get("WhiteElo")
        b_elo = row.get("BlackElo")
        res = row.get("Result")
        movetext = row.get("movetext")

        if (
            w_elo is None
            or b_elo is None
            or w_elo < min_elo
            or b_elo < min_elo
            or res not in RESULT_TO_TOKEN
            or not movetext
        ):
            yield False, None, None
            continue

        yield True, res, movetext


def prepare_dataset(
    candidates: Iterator[Tuple[bool, Optional[str], Optional[str]]],
    source_name: str,
    output_dir: Path,
    max_games: int = 250_000,
    min_elo: int = 1800,
    min_plies: int = 30,
    val_every: int = 50,
) -> None:
    tokenizer = UCITokenizer()
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_dir / "vocab.json")

    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"

    scanned = 0
    accepted = 0
    train_tokens = 0
    val_tokens = 0
    train_buf: list[int] = []
    val_buf: list[int] = []
    flush_size = 200_000

    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        pbar = tqdm(total=max_games, desc=f"Filtering {min_elo}+ Elo games", unit="games")

        for passed, result, movetext in candidates:
            scanned += 1
            if not passed or result is None or movetext is None:
                continue

            game = chess.pgn.read_game(io.StringIO(movetext))
            if game is None:
                continue

            moves = [m.uci() for m in game.mainline_moves()]
            if len(moves) < min_plies:
                continue

            try:
                token_ids = tokenizer.encode_game(moves, result=result)
            except KeyError:
                continue

            accepted += 1
            pbar.update(1)

            if accepted % val_every == 0:
                val_buf.extend(token_ids)
                val_tokens += len(token_ids)
                if len(val_buf) >= flush_size:
                    np.asarray(val_buf, dtype=np.uint16).tofile(f_val)
                    val_buf.clear()
            else:
                train_buf.extend(token_ids)
                train_tokens += len(token_ids)
                if len(train_buf) >= flush_size:
                    np.asarray(train_buf, dtype=np.uint16).tofile(f_train)
                    train_buf.clear()

            if accepted >= max_games:
                break

        if train_buf:
            np.asarray(train_buf, dtype=np.uint16).tofile(f_train)
        if val_buf:
            np.asarray(val_buf, dtype=np.uint16).tofile(f_val)
        pbar.close()

    meta = {
        "source": source_name,
        "min_elo": min_elo,
        "min_plies": min_plies,
        "scanned_games": scanned,
        "accepted_games": accepted,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "vocab_size": tokenizer.vocab_size,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Dataset Preparation Complete ===")
    print(f"Source:         {source_name}")
    print(f"Scanned games:  {scanned:,}")
    print(f"Accepted games: {accepted:,} (min Elo >= {min_elo}, min plies >= {min_plies})")
    print(f"Train tokens:   {train_tokens:,} -> {train_path} ({train_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Val tokens:     {val_tokens:,} -> {val_path} ({val_path.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build uint16 chess token shards from Hugging Face or local PGN.")
    parser.add_argument("--hf", action="store_true", help="Stream from Lichess/standard-chess-games on Hugging Face")
    parser.add_argument("--year", type=int, default=2016)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--input", type=Path, default=None, help="Path to local .pgn.zst or .pgn file")
    parser.add_argument("--output-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--max-games", type=int, default=250_000)
    parser.add_argument("--min-elo", type=int, default=1800)
    parser.add_argument("--min-plies", type=int, default=30)
    args = parser.parse_args()

    if args.hf:
        candidates = iter_hf_candidates(args.year, args.month, args.min_elo)
        source_name = f"hf://Lichess/standard-chess-games/{args.year}-{args.month:02d}"
    elif args.input is not None:
        candidates = iter_local_pgn_candidates(args.input, args.min_elo)
        source_name = args.input.name
    else:
        raise ValueError("Pass either --hf or --input <path_to_pgn>")

    prepare_dataset(
        candidates=candidates,
        source_name=source_name,
        output_dir=args.output_dir,
        max_games=args.max_games,
        min_elo=args.min_elo,
        min_plies=args.min_plies,
    )


if __name__ == "__main__":
    main()