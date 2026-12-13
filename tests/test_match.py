import chess

from castle.match import OPENINGS, elo_diff, elo_mle


def test_openings_are_legal():
    for line in OPENINGS:
        b = chess.Board()
        for u in line.split():
            b.push_uci(u)  # raises on illegal moves
    # Net-vs-net gates are deterministic: a repeated (opening, colour) pair replays the
    # same game, so the default 100-game gate needs 50 distinct openings.
    assert len(set(OPENINGS)) == len(OPENINGS) >= 50


def test_elo_helpers():
    d, _ = elo_diff(0.5, 100)
    assert abs(d) < 1e-6
    e, lo, hi = elo_mle([(1500.0, 50.0, 100), (1700.0, 24.0, 100)])
    assert lo <= e <= hi and 1450 < e < 1600
