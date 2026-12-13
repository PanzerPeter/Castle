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
_VALUE = np.array([0, 1, 3, 3, 5, 9, 100])  # by piece type, index 0 unused
_PHASE = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}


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


def _bits(masks: list[int]) -> np.ndarray:
    """(n,) python int bitboards -> (n, 64) bool, index = square."""
    a = np.array(masks, dtype=np.uint64).view(np.uint8).reshape(len(masks), 8)
    return np.unpackbits(a, axis=1, bitorder="little").astype(bool)


@dataclass(slots=True)
class Encoded:
    sq: np.ndarray  # (64, N_SQ_FEAT) uint8, side-to-move frame
    glob: np.ndarray  # (N_GLOB_FEAT,) uint8
    moves: list[chess.Move]  # legal moves in real board coordinates
    idx: np.ndarray  # (len(moves),) int64 policy indices


def encode(board: chess.Board) -> Encoded:
    """Encode `board` (with its move stack, for repetitions) for the network."""
    turn = board.turn
    reps = (2 if board.is_repetition(3) else 1) if board.is_repetition(2) else 0
    b = board.copy(stack=False) if turn == chess.WHITE else board.mirror()
    # From here on "white" is us.

    sq = np.zeros((64, N_SQ_FEAT), np.int32)
    glob = np.zeros(N_GLOB_FEAT, np.int32)

    pmap = b.piece_map()
    psq = np.fromiter(pmap.keys(), np.int64, len(pmap))
    ptype = np.fromiter((p.piece_type for p in pmap.values()), np.int64, len(pmap))
    pown = np.fromiter((p.color for p in pmap.values()), bool, len(pmap))
    sq[psq, 0] = ptype + np.where(pown, 0, 6)

    att = _bits([b.attacks_mask(int(s)) for s in psq])
    own_att = att[pown].sum(0)
    opp_att = att[~pown].sum(0)
    sq[:, 1] = own_att
    sq[:, 2] = opp_att
    lva_own = np.where(att[pown], ptype[pown][:, None], 7).min(0)
    lva_opp = np.where(att[~pown], ptype[~pown][:, None], 7).min(0)
    lva_own[lva_own == 7] = 0
    lva_opp[lva_opp == 7] = 0
    sq[:, 3] = lva_own
    sq[:, 4] = lva_opp

    not_king = ptype != chess.KING
    defenders = np.where(pown, own_att[psq], opp_att[psq])
    attackers = np.where(pown, opp_att[psq], own_att[psq])
    enemy_lva = np.where(pown, lva_opp[psq], lva_own[psq])
    hanging = not_king & (attackers > 0) & (defenders == 0)
    lower = (enemy_lva > 0) & (_VALUE[enemy_lva] < _VALUE[ptype])
    rays_us, rays_them = chess.BB_RAYS[b.king(chess.WHITE) or 0], chess.BB_RAYS[b.king(chess.BLACK) or 0]
    pinned = [  # only pieces on a line through their own king can be pinned
        bool(nk) and bool((rays_us if c else rays_them)[int(s)]) and b.is_pinned(bool(c), int(s))
        for s, c, nk in zip(psq, pown, not_king)
    ]
    sq[psq, 5] = pinned
    sq[psq, 6] = hanging
    sq[psq, 7] = lower

    own_k = b.king(chess.WHITE)
    opp_k = b.king(chess.BLACK)
    assert own_k is not None and opp_k is not None, "both kings must be on the board"
    zones = _bits(
        [
            chess.BB_KING_ATTACKS[own_k] | chess.BB_SQUARES[own_k],
            chess.BB_KING_ATTACKS[opp_k] | chess.BB_SQUARES[opp_k],
        ]
    )
    sq[:, 8] = zones[0]
    sq[:, 9] = zones[1]

    # Pawn structure.
    pawn_files = np.zeros((2, 8), np.int32)  # [us, them]
    pawns = [(int(s), bool(c)) for s, t, c in zip(psq, ptype, pown) if t == chess.PAWN]
    for s, c in pawns:
        pawn_files[0 if c else 1, s & 7] += 1
    for s, c in pawns:
        f, r = s & 7, s >> 3
        side = 0 if c else 1
        adj = pawn_files[side, max(f - 1, 0) : f + 2].sum() - pawn_files[side, f]
        sq[s, 11] = adj == 0
        sq[s, 12] = pawn_files[side, f] > 1
        passed = True
        for s2, c2 in pawns:
            if c2 != c and abs((s2 & 7) - f) <= 1:
                r2 = s2 >> 3
                if (c and r2 > r) or (not c and r2 < r):
                    passed = False
                    break
        sq[s, 10] = passed

    if b.ep_square is not None and b.has_legal_en_passant():
        sq[b.ep_square, 13] = 1
        glob[4] = 1

    moves_b = list(b.legal_moves)
    for m in moves_b:
        sq[m.to_square, 14] += 1
        sq[m.from_square, 15] += 1
    them = b.copy(stack=False)
    them.turn = chess.BLACK
    them.ep_square = None
    opp_mob = 0
    for m in them.pseudo_legal_moves:
        sq[m.from_square, 15] += 1
        opp_mob += 1

    # Global features.
    glob[0] = b.has_kingside_castling_rights(chess.WHITE)
    glob[1] = b.has_queenside_castling_rights(chess.WHITE)
    glob[2] = b.has_kingside_castling_rights(chess.BLACK)
    glob[3] = b.has_queenside_castling_rights(chess.BLACK)
    glob[5] = b.halfmove_clock
    glob[6] = reps
    glob[7] = b.is_check()
    phase = 0
    for i, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
        n_own = chess.popcount(b.pieces_mask(pt, chess.WHITE))
        n_opp = chess.popcount(b.pieces_mask(pt, chess.BLACK))
        glob[8 + i] = n_own
        glob[13 + i] = n_opp
        phase += _PHASE.get(pt, 0) * (n_own + n_opp)
    glob[18] = glob[10] >= 2
    glob[19] = glob[15] >= 2
    glob[20] = len(moves_b)
    glob[21] = opp_mob
    glob[22] = min(phase, 24)
    glob[23] = _shelter(b, own_k, chess.WHITE)
    glob[24] = _shelter(b, opp_k, chess.BLACK)
    glob[25] = int((hanging & pown).sum())
    glob[26] = int((hanging & ~pown).sum())
    glob[27] = _open_files(pawn_files[0], own_k & 7)
    glob[28] = _open_files(pawn_files[1], opp_k & 7)

    if turn == chess.WHITE:
        moves = moves_b
    else:
        moves = [chess.Move(m.from_square ^ 56, m.to_square ^ 56, m.promotion) for m in moves_b]
    idx = np.fromiter((move_index(m, chess.WHITE) for m in moves_b), np.int64, len(moves_b))
    return Encoded(
        np.clip(sq, 0, 255).astype(np.uint8), np.clip(glob, 0, 255).astype(np.uint8), moves, idx
    )


def _shelter(b: chess.Board, k: int, color: chess.Color) -> int:
    """Own pawns on the three files around the king, one and two ranks ahead."""
    kf, kr = k & 7, k >> 3
    step = 1 if color == chess.WHITE else -1
    pawns = b.pieces_mask(chess.PAWN, color)
    n = 0
    for f in range(max(kf - 1, 0), min(kf + 2, 8)):
        for dr in (1, 2):
            r = kr + step * dr
            if 0 <= r < 8 and pawns >> (r * 8 + f) & 1:
                n += 1
    return n


def _open_files(own_pawn_files: np.ndarray, kf: int) -> int:
    """Files around the king with none of the king owner's pawns."""
    return int((own_pawn_files[max(kf - 1, 0) : kf + 2] == 0).sum())


def legal_padded(idx: np.ndarray) -> np.ndarray:
    """Legal policy indices padded with -1 to MAX_LEGAL (int16)."""
    out = np.full(MAX_LEGAL, -1, np.int16)
    out[: len(idx)] = idx
    return out
