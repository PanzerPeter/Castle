import chess
import numpy as np

from castle.search import MCTS, SearchConfig, run


def uniform(encs):
    return [(np.zeros(len(e.idx)), np.array([0.0, 1.0, 0.0]), 0.0) for e in encs]


def _check_visits(node):
    if node.P is None:
        return
    for ch, n in zip(node.children, node.N):
        if ch is not None:
            assert ch.n == n
            _check_visits(ch)


def test_finds_mate_in_one_both_colours():
    t = MCTS(chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), SearchConfig(leaves_per_step=4))
    run([t], uniform, 400)
    assert t.best_move() == chess.Move.from_uci("a1a8")
    t = MCTS(chess.Board("6k1/5ppp/8/8/8/8/r4PPP/6K1 b - - 0 1"), SearchConfig(leaves_per_step=8))
    run([t], uniform, 2000)
    assert t.best_move() == chess.Move.from_uci("a2a1")


def test_visit_accounting_with_virtual_loss():
    t = MCTS(chess.Board(), SearchConfig(leaves_per_step=8))
    run([t], uniform, 500)
    assert abs(t.root.N.sum() - (t.root.n - 1)) < 1e-9  # root expansion is the extra visit
    _check_visits(t.root)


def test_batched_trees_and_reuse():
    trees = [MCTS(chess.Board(), SearchConfig(leaves_per_step=2, dirichlet_eps=0.25)) for _ in range(4)]
    run(trees, uniform, [50, 100, 50, 100])
    assert [t.root.n >= p for t, p in zip(trees, [50, 100, 50, 100])]
    t = trees[0]
    mv = t.best_move()
    n_child = t.root.children[t.root.moves.index(mv)].n
    t.advance(mv)
    assert t.root.n == n_child


def test_terminal_root_and_draw_rules():
    t = MCTS(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), SearchConfig())  # black is stalemated
    run([t], uniform, 10)
    assert t.root.terminal == 0.0
