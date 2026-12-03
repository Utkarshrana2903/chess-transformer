import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

FILES = "abcdefgh"
RANKS = "12345678"
PROMOTIONS = ("q", "r", "b", "n")

SPECIAL_TOKENS = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<W_WIN>",
    "<B_WIN>",
    "<DRAW>",
)

RESULT_TO_TOKEN = {
    "1-0": "<W_WIN>",
    "0-1": "<B_WIN>",
    "1/2-1/2": "<DRAW>",
}


def generate_all_uci_moves() -> List[str]:
    """Deterministically enumerates all 1,968 legally possible UCI moves in standard chess."""
    moves = set()

    for f1 in range(8):
        for r1 in range(8):
            src = f"{FILES[f1]}{RANKS[r1]}"
            for f2 in range(8):
                for r2 in range(8):
                    if f1 == f2 and r1 == r2:
                        continue
                    df = abs(f2 - f1)
                    dr = abs(r2 - r1)
                    dst = f"{FILES[f2]}{RANKS[r2]}"

                    # Queen-like moves (covers rook, bishop, queen, king, pawn pushes, castling, en passant)
                    is_queen = (df == 0) or (dr == 0) or (df == dr)
                    # Knight jumps
                    is_knight = (df == 1 and dr == 2) or (df == 2 and dr == 1)

                    if is_queen or is_knight:
                        moves.add(src + dst)

                    # Pawn promotions: white (rank 7 -> 8) and black (rank 2 -> 1)
                    if df <= 1 and ((r1 == 6 and r2 == 7) or (r1 == 1 and r2 == 0)):
                        for promo in PROMOTIONS:
                            moves.add(src + dst + promo)

    return sorted(moves)


class UCITokenizer:
    """Lossless, zero-UNK move-level tokenizer for chess UCI sequences."""

    def __init__(self, vocab: Optional[Sequence[str]] = None):
        if vocab is None:
            vocab = list(SPECIAL_TOKENS) + generate_all_uci_moves()

        self.id_to_token: List[str] = list(vocab)
        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}

        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.w_win_id = self.token_to_id["<W_WIN>"]
        self.b_win_id = self.token_to_id["<B_WIN>"]
        self.draw_id = self.token_to_id["<DRAW>"]
        self._special_ids = {self.token_to_id[t] for t in SPECIAL_TOKENS}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def encode_moves(self, moves: Sequence[str]) -> List[int]:
        return [self.token_to_id[m] for m in moves]

    def encode_game(
        self,
        moves: Sequence[str],
        result: Optional[str] = None,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        if result is not None:
            res_tok = RESULT_TO_TOKEN.get(result)
            if res_tok is None:
                raise ValueError(f"Unsupported game result: {result!r}")
            ids.append(self.token_to_id[res_tok])
        ids.extend(self.token_to_id[m] for m in moves)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special: bool = False) -> List[str]:
        if skip_special:
            return [self.id_to_token[i] for i in token_ids if i not in self._special_ids]
        return [self.id_to_token[i] for i in token_ids]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.id_to_token, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "UCITokenizer":
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=vocab)