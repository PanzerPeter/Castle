import math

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
    d, decisive = elo_diff([1.0, 0.0] * 50)
    assert abs(d) < 1e-6 and 60 < decisive < 75  # the classic +/- 68 for 100 decisive games
    _, drawish = elo_diff([1.0, 0.0] * 25 + [0.5] * 50)
    assert abs(drawish - decisive / math.sqrt(2)) < 1e-6  # half the decisive games: half the variance
    e, lo, hi = elo_mle([(1500.0, 50.0, 100), (1700.0, 24.0, 100)])
    assert lo <= e <= hi and 1450 < e < 1600
