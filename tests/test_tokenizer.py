import random
import chess
import numpy as np

from src.config import ModelConfig
from src.tokenizer import SPECIAL_TOKENS, UCITokenizer


def test_vocab_size_and_uint16_bounds():
    tok = UCITokenizer()
    assert tok.vocab_size == 1974
    assert tok.vocab_size == ModelConfig().vocab_size
    assert tok.vocab_size < np.iinfo(np.uint16).max
    for idx, special in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id[special] == idx


def test_edge_case_moves_present():
    tok = UCITokenizer()
    edge_moves = [
        "e1g1", "e1c1", "e8g8", "e8c8",  # Castling (both sides)
        "e7e8q", "e7e8n", "a7b8r",       # White promotions & capture-promotions
        "d2d1q", "d2d1b", "g2f1n",       # Black promotions & capture-promotions
        "e5d6",                          # En passant capture square
    ]
    for move in edge_moves:
        assert move in tok.token_to_id, f"Missing edge-case move: {move}"


def test_lossless_roundtrip_500_random_games():
    tok = UCITokenizer()
    rng = random.Random(42)
    total_moves = 0

    for game_idx in range(500):
        board = chess.Board()
        moves = []
        for _ in range(120):
            if board.is_game_over():
                break
            move = rng.choice(list(board.legal_moves))
            moves.append(move.uci())
            board.push(move)

        result = ["1-0", "0-1", "1/2-1/2"][game_idx % 3]
        encoded = tok.encode_game(moves, result=result)
        decoded_moves = tok.decode(encoded, skip_special=True)

        assert decoded_moves == moves
        assert encoded[0] == tok.bos_id
        assert encoded[-1] == tok.eos_id
        total_moves += len(moves)

    assert total_moves > 20000


def test_save_and_load(tmp_path):
    tok = UCITokenizer()
    vocab_file = tmp_path / "vocab.json"
    tok.save(vocab_file)
    reloaded = UCITokenizer.load(vocab_file)
    assert reloaded.id_to_token == tok.id_to_token