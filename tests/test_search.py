import time

import chess
import numpy as np
import pytest
import torch

from castle import _core
from castle.encode import encode
from castle.model import ChessNet, ModelConfig
from castle.search import MCTS, Budget, Evaluator, SearchConfig, _Control, run


def uniform(sq, glob, legal, keys):
    B, L = legal.shape
    return np.zeros((B, L), np.float32), np.tile(np.float32([0, 1, 0]), (B, 1)), np.zeros(B, np.float32)


def first_move_favoured(sq, glob, legal, keys):
    logits, wdl, ml = uniform(sq, glob, legal, keys)
    logits[:, 0] = 8.0
    return logits, wdl, ml


def test_finds_mate_in_one_both_colours():
    t = MCTS(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), SearchConfig(leaves_per_step=4))
    run([t], uniform, Budget.fixed(400))
    assert t.best_move() == chess.Move.from_uci("a1a8")
    t = MCTS(chess.Board("6k1/5ppp/8/8/8/8/r4PPP/6K1 b - - 0 1"), SearchConfig(leaves_per_step=8))
    run([t], uniform, Budget.fixed(2000))
    assert t.best_move() == chess.Move.from_uci("a2a1")


def test_visit_accounting_with_virtual_loss():
    t = MCTS(chess.Board(), SearchConfig(leaves_per_step=8))
    run([t], uniform, Budget.fixed(500))
    N, _ = t.tree.edges()
    assert N.sum() == t.n - 1  # root expansion is the extra visit, no virtual loss left behind


def test_fixed_budget_is_exact_and_forced_moves_stop_at_once():
    t = MCTS(chess.Board(), SearchConfig())
    assert run([t], uniform, Budget.fixed(123)) == [123]
    t = MCTS(chess.Board("k7/8/8/8/8/8/1r6/K7 w - - 0 1"), SearchConfig())  # Ka1 has one move
    assert run([t], uniform, Budget.fixed(100)) == [1]


def test_batched_trees_and_reuse():
    trees = [MCTS(chess.Board(), SearchConfig(leaves_per_step=2, dirichlet_eps=0.25)) for _ in range(4)]
    counts = run(trees, uniform, [Budget.fixed(p) for p in (50, 100, 50, 100)])
    assert all(c >= p for c, p in zip(counts, (50, 100, 50, 100)))
    t = trees[0]
    mv = t.best_move()
    N, _ = t.tree.edges()
    n_child = N[t.moves().index(mv)]
    t.advance(mv)
    assert t.n == n_child and t.board.peek() == mv


def test_terminal_root():
    t = MCTS(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), SearchConfig())  # black is stalemated
    run([t], uniform, Budget.fixed(10))
    assert t.terminal == 0.0


def test_pruned_budget_saves_playouts_without_changing_the_move():
    full = MCTS(chess.Board(), SearchConfig())
    run([full], first_move_favoured, Budget.fixed(400))
    pruned = MCTS(chess.Board(), SearchConfig())
    (spent,) = run([pruned], first_move_favoured, Budget.pruned(400))
    assert spent < 400 and pruned.best_move() == full.best_move()


class _StubTree:
    """Root statistics for _Control without a search."""

    def __init__(self, N, Q):
        self.N, self.W = np.asarray(N, float), np.asarray(N, float) * np.asarray(Q, float)
        self.n, self.terminal, self.expanded = int(self.N.sum()) + 1, None, True
        self.tree = self

    def edges(self):
        return self.N, self.W

    def previous_q(self):
        return None

    def root_q(self):
        return 0.0

    def set(self, N, Q):
        self.N[:], self.W[:] = N, np.multiply(N, Q)
        self.n = int(self.N.sum()) + 1


def test_adaptive_budget_floor_extension_and_cap():
    b = Budget.adaptive_playouts(200, min_playouts=50, max_playouts=400)
    # The leader is far ahead, but nothing stops before the floor.
    t = _StubTree([1, 0, 0], [0.5, 0, 0])
    c = _Control(t, b, 0.0)
    t.set([41, 0, 0], [0.5, 0, 0])
    assert not c.done(0.0)
    # Stable at the soft limit (leader has the best Q) -> stop.
    t = _StubTree([0, 0], [0, 0])
    c = _Control(t, b, 0.0)
    t.set([190, 10], [0.3, 0.1])
    c._track_best(t.N, t.W, 0)  # the leader has been best since the start
    assert c.done(0.0)
    # Unstable at the soft limit (a well-visited move has the higher Q) -> extend, but never past the cap.
    t = _StubTree([0, 0], [0, 0])
    c = _Control(t, b, 0.0)
    t.set([110, 90], [0.1, 0.3])
    assert not c.done(0.0) and c.limit == 300
    t.set([210, 190], [0.1, 0.3])
    assert c.done(0.0)


def test_timed_budget_runs_on_a_reused_root():
    t = MCTS(chess.Board(), SearchConfig())
    run([t], uniform, Budget.fixed(50))  # the root is expanded before the timed search starts
    t0 = time.monotonic()
    (spent,) = run([t], uniform, Budget.timed(0.2))
    assert spent > 0 and time.monotonic() - t0 >= 0.2


def test_kld_gain_stops_when_visits_settle():
    b = Budget(1000, 0, 1000, kld_min_gain=1e-4)
    t = _StubTree([60, 40], [0, 0])
    c = _Control(t, b, 0.0)
    assert not c._kld_converged(np.array([60.0, 40.0]))  # first snapshot
    assert c._kld_converged(np.array([120.0, 80.0]))  # same distribution: zero gain


def test_evaluator_gathers_legal_logits_and_caches():
    torch.manual_seed(0)
    model = ChessNet(ModelConfig(d=32, layers=1, heads=2))
    ev = Evaluator(model, "cpu", cache_size=8)
    boards = [chess.Board(), chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")]
    encs = [encode(b) for b in boards]
    L = max(len(e.idx) for e in encs)
    legal = np.full((2, L), -1, np.int16)
    for i, e in enumerate(encs):
        legal[i, :len(e.idx)] = e.idx
    sq, glob = np.stack([e.sq for e in encs]), np.stack([e.glob for e in encs])
    keys = np.array([1, 2], np.uint64)
    logits, wdl, ml = ev(sq, glob, legal, keys)
    with torch.no_grad():
        full = model.infer(torch.from_numpy(sq), torch.from_numpy(glob))["policy"].numpy()
    for i, e in enumerate(encs):
        assert np.allclose(logits[i, :len(e.idx)], full[i, e.idx], atol=1e-5)
    ev._evaluate = None  # a cache miss would now fail
    again = ev(sq, glob, legal, keys)
    for i, e in enumerate(encs):
        n = len(e.idx)
        assert np.array_equal(again[0][i, :n], logits[i, :n]) and np.array_equal(again[1][i], wdl[i])


def test_mate_on_the_hundredth_ply_is_mate_not_a_fifty_move_draw():
    t = MCTS(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 99 60"), SearchConfig(leaves_per_step=4))
    run([t], uniform, Budget.fixed(400))
    assert t.best_move() == chess.Move.from_uci("a1a8") and t.root_q() > 0.5


def test_pipelined_run_matches_budgets_and_finds_mate():
    boards = [chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), chess.Board()] * 2
    trees = [MCTS(b, SearchConfig(leaves_per_step=4)) for b in boards]
    plain = [MCTS(b, SearchConfig(leaves_per_step=4)) for b in boards]
    assert run(trees, uniform, Budget.fixed(300), pipeline=True) == run(plain, uniform, Budget.fixed(300))
    assert trees[0].best_move() == chess.Move.from_uci("a1a8")
    assert all(t.tree.edges()[0].sum() == t.n - 1 for t in trees)  # no virtual loss left behind


def test_static_padding_gives_the_same_outputs():
    torch.manual_seed(0)
    model = ChessNet(ModelConfig(d=32, layers=1, heads=2))
    ev = Evaluator(model, "cpu")
    trees = [MCTS(chess.Board(), SearchConfig(leaves_per_step=3)) for _ in range(3)]
    run(trees, ev, Budget.fixed(5))
    batch = _core.gather([t.tree for t in trees])
    want = ev(*batch)
    ev.static = True  # the TPU / CUDA-graph path: bucketed batch, MAX_LEGAL width
    got = ev(*batch)
    for a, b in zip(want, got):
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-5)
    _core.apply([t.tree for t in trees], *got)


def test_advance_refuses_pending_leaves():
    t = MCTS(chess.Board(), SearchConfig())
    run([t], uniform, Budget.fixed(10))
    _core.gather([t.tree])
    with pytest.raises(ValueError):
        t.advance(t.best_move())
    with pytest.raises(Exception):
        _core.gather([t.tree, t.tree])  # same tree twice: an error, not a panic
