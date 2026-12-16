import random

import chess
import numpy as np

from castle.encode import GLOB_NAMES, POLICY_SIZE, encode, index_move, move_index


def test_attack_counts_match_python_chess_both_sides():
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    e = encode(b)
    for s in chess.SQUARES:
        assert e.sq[s, 1] == len(b.attackers(chess.WHITE, s))
        assert e.sq[s, 2] == len(b.attackers(chess.BLACK, s))
    b.push_san("Qxf7+")  # black to move: board is mirrored, "own" = black
    e = encode(b)
    for s in chess.SQUARES:
        assert e.sq[s ^ 56, 1] == len(b.attackers(chess.BLACK, s))
        assert e.sq[s ^ 56, 2] == len(b.attackers(chess.WHITE, s))
    assert e.glob[GLOB_NAMES.index("in_check")] == 1


def test_random_games_match_python_chess():
    """Legal moves, indices, attack counts and repetitions agree with python-chess."""
    rng = random.Random(1)
    reps = GLOB_NAMES.index("repetitions")
    for _ in range(30):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < 150:
            e = encode(b)
            assert set(e.moves) == set(b.legal_moves)
            assert len(set(e.idx.tolist())) == len(e.moves)
            assert e.idx.max() < POLICY_SIZE
            for m, i in zip(e.moves, e.idx):
                assert move_index(m, b.turn) == i
                assert index_move(int(i), b) == m
            flip = 0 if b.turn == chess.WHITE else 56
            for s in chess.SQUARES:
                assert e.sq[s ^ flip, 1] == len(b.attackers(b.turn, s))
                assert e.sq[s ^ flip, 2] == len(b.attackers(not b.turn, s))
            assert e.glob[reps] == (2 if b.is_repetition(3) else 1 if b.is_repetition(2) else 0)
            quiet = [m for m in e.moves if not b.is_capture(m)]  # shuffling pieces makes repetitions
            b.push(rng.choice(quiet if quiet and rng.random() < 0.5 else e.moves))


def test_underpromotions_are_distinct():
    b = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    e = encode(b)
    promos = {m.promotion: i for m, i in zip(e.moves, e.idx) if m.from_square == chess.A7}
    assert set(promos) == {chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT}
    assert promos[chess.QUEEN] == chess.A7 * 64 + chess.A8
    assert all(promos[p] >= 4096 for p in (chess.ROOK, chess.BISHOP, chess.KNIGHT))


def test_color_symmetry():
    """A position and its colour-flipped mirror encode identically."""
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    e1, e2 = encode(b), encode(b.mirror())
    assert np.array_equal(e1.sq, e2.sq) and np.array_equal(e1.glob, e2.glob)
    assert sorted(e1.idx.tolist()) == sorted(e2.idx.tolist())


def test_hanging_and_pins():
    b = chess.Board("4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1")  # knight on d2 pinned by the bishop
    e = encode(b)
    assert e.sq[chess.D2, 5] == 1  # pinned
    assert e.sq[chess.B4, 6] == 0  # bishop is attacked? no: knight is pinned but still "attacks"
