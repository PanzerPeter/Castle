"""Board and move encoding.

Everything is expressed from the side to move's perspective: when black is to
move the board is mirrored vertically and the colours are swapped, so the
network always sees "us" moving up the board as white.

Features are stored as small unsigned integers (uint8) so data workers can
ship them cheaply; the model rescales them with SQ_SCALE / GLOB_SCALE.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from . import _core

# Policy layout: from*64 + to for every move (queen promotions included),
# then 72 under-promotion slots: (from_file * 3 + direction) * 3 + piece.
POLICY_SIZE = 4096 + 72
MAX_LEGAL = 256  # the maximum in any legal chess position is 218

# Square feature columns. Column 0 is the piece code (0 empty, 1..6 our
# P N B R Q K, 7..12 their P N B R Q K); the rest are numeric.
SQ_PIECE = 0
SQ_NAMES = (
    "piece",
    "own_attackers",
    "opp_attackers",
    "own_lva",  # piece type of our least valuable attacker (0 = none)
    "opp_lva",
    "pinned",
    "hanging",  # attacked by the enemy and undefended
    "attacked_by_lower",  # an enemy attacker is worth less than the piece
    "own_king_zone",
    "opp_king_zone",
    "passed_pawn",
    "isolated_pawn",
    "doubled_pawn",
    "ep_target",
    "own_move_dests",  # how many of our legal moves land here
    "piece_mobility",  # legal (ours) / pseudo-legal (theirs) moves of the piece
)
N_SQ_FEAT = len(SQ_NAMES)

GLOB_NAMES = (
    "own_castle_k",
    "own_castle_q",
    "opp_castle_k",
    "opp_castle_q",
    "ep_available",
    "halfmove_clock",
    "repetitions",
    "in_check",
    "own_pawns",
    "own_knights",
    "own_bishops",
    "own_rooks",
    "own_queens",
    "opp_pawns",
    "opp_knights",
    "opp_bishops",
    "opp_rooks",
    "opp_queens",
    "own_bishop_pair",
    "opp_bishop_pair",
    "own_mobility",
    "opp_mobility",
    "phase",  # N,B = 1, R = 2, Q = 4, capped at 24
    "own_king_shelter",
    "opp_king_shelter",
    "own_hanging",
    "opp_hanging",
    "own_king_open_files",
    "opp_king_open_files",
)
N_GLOB_FEAT = len(GLOB_NAMES)

# Rescaling applied in the model to the numeric columns (SQ column 0 excluded).
SQ_SCALE = np.array(
    [1 / 4, 1 / 4, 1 / 6, 1 / 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 / 4, 1 / 8], np.float32
)
GLOB_SCALE = np.array(
    [1, 1, 1, 1, 1, 1 / 100, 1 / 2, 1]
    + [1 / 8, 1 / 2, 1 / 2, 1 / 2, 1] * 2
    + [1, 1, 1 / 40, 1 / 40, 1 / 24, 1 / 3, 1 / 3, 1 / 2, 1 / 2, 1 / 3, 1 / 3],
    np.float32,
)
assert SQ_SCALE.shape[0] == N_SQ_FEAT - 1 and GLOB_SCALE.shape[0] == N_GLOB_FEAT

MIRROR = np.arange(64) ^ 56  # vertical flip of a square index
_PROMO = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
_PROMO_PIECE = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def move_index(move: chess.Move, turn: chess.Color) -> int:
    """Policy index of `move`, played by `turn`, in that side's own frame."""
    f, t = move.from_square, move.to_square
    if turn == chess.BLACK:
        f ^= 56
        t ^= 56
    if move.promotion in _PROMO:
        ff, tf = f & 7, t & 7
        return 4096 + (ff * 3 + (tf - ff + 1)) * 3 + _PROMO[move.promotion]
    return f * 64 + t


def index_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of move_index for the side to move on `board` (no legality check)."""
    if index >= 4096:
        k = index - 4096
        piece = _PROMO_PIECE[k % 3]
        ff, d = divmod(k // 3, 3)
        f, t, promo = 48 + ff, 56 + ff + d - 1, piece
    else:
        f, t = divmod(index, 64)
        promo = None
        if f // 8 == 6 and t // 8 == 7:
            pt = board.piece_type_at(f ^ 56 if board.turn == chess.BLACK else f)
            if pt == chess.PAWN:
                promo = chess.QUEEN
    if board.turn == chess.BLACK:
        f ^= 56
        t ^= 56
    return chess.Move(f, t, promo)


@dataclass(slots=True)
class Encoded:
    sq: np.ndarray  # (64, N_SQ_FEAT) uint8, side-to-move frame
    glob: np.ndarray  # (N_GLOB_FEAT,) uint8
    moves: list[chess.Move]  # legal moves in real board coordinates
    idx: np.ndarray  # (len(moves),) int64 policy indices


def encode(board: chess.Board) -> Encoded:
    """Encode `board` (with its move stack, for repetitions) for the network.

    The features are computed by the Rust core (rust/src/encode.rs), which
    follows python-chess rules exactly.
    """
    sq, glob, moves, idx = _core.encode(board.root().fen(), [m.uci() for m in board.move_stack])
    return Encoded(sq, glob, [chess.Move.from_uci(u) for u in moves], idx)


def legal_padded(idx: np.ndarray) -> np.ndarray:
    """Legal policy indices padded with -1 to MAX_LEGAL (int16)."""
    out = np.full(MAX_LEGAL, -1, np.int16)
    out[: len(idx)] = idx
    return out
