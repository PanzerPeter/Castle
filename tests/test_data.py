import json

import chess
import numpy as np

from castle.data import LabelConfig, parse_eval_line, score_to_wdl, supervised_sample, encode_score
from castle.encode import move_index

LC = LabelConfig()


def _rec(obj):
    return parse_eval_line(json.dumps(obj), min_depth=0)


def test_wdl_monotonic_and_normalised():
    prev = -1.0
    for cp in range(-1000, 1001, 50):
        w = score_to_wdl(cp, LC)
        assert abs(w.sum() - 1) < 1e-6 and (w >= 0).all()
        assert w[0] >= prev
        prev = w[0]
    assert score_to_wdl(encode_score(None, 3), LC)[0] == 1
    assert score_to_wdl(-encode_score(None, 3), LC)[2] == 1


def test_threat_and_opp_labels_from_pv():
    rec = _rec({"fen": "2bq1rk1/pr3ppn/1p2p3/7P/2pP1B1P/2P5/PPQ2PB1/R3R1K1 w - -",
                "evals": [{"pvs": [{"cp": 311, "line": "g2e4 f7f5 e4b7 c8b7 f2f3"}], "depth": 36}]})
    s = supervised_sample(rec, LC)
    # e4xb7 captures the rook from b7, then c8xb7 captures the bishop that came from g2
    assert set(np.nonzero(s["threat"])[0]) == {chess.B7, chess.G2}
    assert s["opp"] == move_index(chess.Move.from_uci("f7f5"), chess.BLACK)
    assert s["policy"][move_index(chess.Move.from_uci("g2e4"), chess.WHITE)] == 1


def test_black_to_move_uses_white_pov_scores_and_960_castling():
    rec = _rec({"fen": "r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R b KQkq -",
                "evals": [{"pvs": [{"cp": -20, "line": "e8a8 e1h1"}, {"cp": 0, "line": "e8h8"}], "depth": 30}]})
    s = supervised_sample(rec, LC)
    long_c = s["policy"][move_index(chess.Move.from_uci("e8c8"), chess.BLACK)]
    short_c = s["policy"][move_index(chess.Move.from_uci("e8g8"), chess.BLACK)]
    assert long_c > short_c > 0 and abs(long_c + short_c - 1) < 1e-6  # -20 (white POV) is better for black
    assert s["opp"] == move_index(chess.Move.from_uci("e1g1"), chess.WHITE)


def test_mate_labels():
    rec = _rec({"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - -",
                "evals": [{"pvs": [{"mate": 1, "line": "a1a8"}], "depth": 99}]})
    s = supervised_sample(rec, LC)
    assert s["ml"] == 1 and s["wdl"][0] == 1


def test_skips_bad_lines():
    assert _rec({"fen": "8/8/8/8/8/8/8/8 w - -", "evals": [{"pvs": [], "depth": 30}]}) is None
    shallow = {"fen": "x", "evals": [{"pvs": [{"cp": 1, "line": "e2e4"}], "depth": 5}]}
    assert parse_eval_line(json.dumps(shallow), min_depth=20) is None
