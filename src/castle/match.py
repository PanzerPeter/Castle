"""Matches: the network against Stockfish at fixed Elo (ladder) or against
another checkpoint (arena / gating). Games run in parallel worker processes,
each with its own copy of the network on the GPU.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import numpy as np

from . import log

# Balanced openings (UCI). Every opening is played twice with colours swapped.
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5",
    "e2e4 e7e5 g1f3 b8c6 f1c4",
    "e2e4 e7e5 g1f3 g8f6",
    "e2e4 c7c5 g1f3 d7d6 d2d4",
    "e2e4 c7c5 b1c3",
    "e2e4 c7c5 g1f3 b8c6",
    "e2e4 e7e6 d2d4 d7d5",
    "e2e4 c7c6 d2d4 d7d5",
    "e2e4 d7d6 d2d4 g8f6",
    "e2e4 d7d5 e4d5 d8d5",
    "d2d4 d7d5 c2c4 e7e6",
    "d2d4 d7d5 c2c4 c7c6",
    "d2d4 d7d5 c2c4 d5c4",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",
    "d2d4 g8f6 c2c4 c7c5 d4d5",
    "d2d4 f7f5",
    "d2d4 d7d5 g1f3 g8f6 c1f4",
    "c2c4 e7e5",
    "c2c4 g8f6 b1c3 e7e6",
    "g1f3 d7d5 g2g3",
    "g1f3 g8f6 c2c4 g7g6",
    "e2e4 g7g6 d2d4 f8g7",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4",
    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6",
    "e2e4 e7e5 f2f4",
    "e2e4 e7e5 b1c3",
    "e2e4 c7c5 g1f3 e7e6",
    "e2e4 c7c5 c2c3",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4",
    "e2e4 e7e6 d2d4 d7d5 e4e5",
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "e2e4 g8f6 e4e5 f6d5",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6",
    "e2e4 b7b6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4",
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5",
    "d2d4 g8f6 c2c4 e7e6 g2g3",
    "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5",
    "d2d4 g8f6 c2c4 e7e5",
    "d2d4 g8f6 g1f3 e7e6 c1g5",
    "d2d4 d7d5 c1f4",
    "d2d4 e7e6 c2c4 f8b4",
    "d2d4 c7c5 d4d5",
    "c2c4 c7c5 b1c3 b8c6",
    "c2c4 e7e6 b1c3 d7d5",
    "c2c4 c7c6 d2d4 d7d5",
    "g1f3 d7d5 c2c4",
    "g1f3 c7c5 c2c4",
    "g2g3 d7d5 f1g2",
    "b2b3 e7e5",
]


class UCIPlayer:
    """Any UCI engine; Stockfish with UCI_Elo for a calibrated ladder."""

    def __init__(self, path: str, elo: int | None = None, movetime: float = 0.1,
                 nodes: int | None = None, threads: int = 1, hash_mb: int = 16) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        opts: dict[str, Any] = {"Threads": threads, "Hash": hash_mb}
        if elo is not None:
            opts.update(UCI_LimitStrength=True, UCI_Elo=elo)
        self.engine.configure(opts)
        self.limit = chess.engine.Limit(nodes=nodes) if nodes else chess.engine.Limit(time=movetime)
        self.name = f"sf{elo}" if elo else Path(path).name

    def move(self, board: chess.Board) -> chess.Move:
        mv = self.engine.play(board, self.limit).move
        assert mv is not None
        return chess.Move.from_uci(mv.uci())

    def close(self) -> None:
        self.engine.quit()


# ------------------------------------------------------------- parallel runner


@dataclass
class MatchSpec:
    """`a` is always our network; `b` is a checkpoint path or a Stockfish Elo."""

    a_ckpt: str
    a_playouts: int
    b_ckpt: str | None = None
    b_playouts: int = 0
    b_elo: int | None = None
    stockfish: str | None = None  # any UCI engine path
    b_full: bool = False  # play the engine at full strength; b_elo is then its known rating
    sf_movetime: float = 0.1
    device: str = "cuda"
    concurrent: int = 16  # games per worker played at once
    games: list[tuple[str, bool]] = field(default_factory=list)  # (opening, a_is_white)


@dataclass
class _Live:
    board: chess.Board
    a_white: bool
    slot: int  # index of this game's Stockfish engine
    trees: dict[bool, Any] = field(default_factory=dict)  # is_a -> MCTS, reused across moves


def _worker(spec: MatchSpec) -> list[tuple[float, str]]:
    """Play spec.games, up to spec.concurrent at once.

    Every tree of one network is searched in one batched `run`, so the GPU sees
    batches of games x leaves instead of one game's leaves; Stockfish moves of
    all games run in parallel threads (one engine per slot).
    """
    from concurrent.futures import ThreadPoolExecutor

    from .model import load_checkpoint
    from .search import MCTS, Evaluator, SearchConfig, run

    evs = {True: Evaluator(load_checkpoint(spec.a_ckpt, "cpu")[0], spec.device)}
    if spec.b_ckpt:
        evs[False] = Evaluator(load_checkpoint(spec.b_ckpt, "cpu")[0], spec.device)
    else:
        assert spec.stockfish, "need a stockfish path"
    playouts = {True: spec.a_playouts, False: spec.b_playouts}
    names = {True: "A:" + Path(spec.a_ckpt).stem,
             False: "B:" + Path(spec.b_ckpt).stem if spec.b_ckpt
             else f"{Path(spec.stockfish or '').name}@{spec.b_elo}" if spec.b_full else f"sf{spec.b_elo}"}
    cfg = SearchConfig(leaves_per_step=8)
    conc = max(1, min(spec.concurrent, len(spec.games)))
    engines = [] if spec.b_ckpt else [UCIPlayer(spec.stockfish or "", None if spec.b_full else spec.b_elo,
                                                spec.sf_movetime)
                                      for _ in range(conc)]
    pool = ThreadPoolExecutor(conc)
    todo = list(enumerate(spec.games))[::-1]
    live: dict[int, _Live] = {}  # schedule index -> game
    out: dict[int, tuple[float, str]] = {}

    def push(g: _Live, mv: chess.Move) -> None:
        g.board.push(mv)
        for t in g.trees.values():
            t.advance(mv)

    def over(g: _Live) -> bool:
        return g.board.is_game_over(claim_draw=True) or g.board.ply() >= 400

    try:
        while todo or live:
            free = sorted(set(range(conc)) - {g.slot for g in live.values()})
            while todo and free:
                i, (opening, a_white) = todo.pop()
                b = chess.Board()
                for u in opening.split():
                    b.push_uci(u)
                live[i] = _Live(b, a_white, free.pop())
            for is_a, ev in evs.items():
                mine = [g for g in live.values()
                        if not over(g) and (g.board.turn == chess.WHITE) == (g.a_white == is_a)]
                for g in mine:
                    if is_a not in g.trees:
                        g.trees[is_a] = MCTS(g.board, cfg, ev)
                run([g.trees[is_a] for g in mine], ev, playouts[is_a])
                for g in mine:
                    push(g, g.trees[is_a].best_move())
            if engines:
                sf = [g for g in live.values() if not over(g) and (g.board.turn == chess.WHITE) != g.a_white]
                for g, mv in zip(sf, pool.map(lambda g: engines[g.slot].move(g.board), sf)):
                    push(g, mv)
            for i, g in list(live.items()):
                if not over(g):
                    continue
                game = chess.pgn.Game.from_board(g.board)
                game.headers["White"], game.headers["Black"] = (
                    (names[True], names[False]) if g.a_white else (names[False], names[True]))
                r = g.board.result(claim_draw=True) if g.board.is_game_over(claim_draw=True) else "1/2-1/2"
                game.headers["Result"] = r
                score = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
                out[i] = (score if g.a_white else 1 - score, str(game))
                del live[i]
    finally:
        pool.shutdown()
        for e in engines:
            e.close()
    return [out[i] for i in sorted(out)]


def run_match(base: MatchSpec, n_games: int, workers: int, seed: int = 0) -> list[tuple[float, str]]:
    rng = random.Random(seed)
    openings = OPENINGS[:]
    rng.shuffle(openings)
    schedule = [(openings[(i // 2) % len(openings)], i % 2 == 0) for i in range(n_games)]
    specs = []
    for w in range(workers):
        part = schedule[w::workers]
        if part:
            specs.append(MatchSpec(**{**base.__dict__, "games": part}))
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(specs)) as pool:
        results = pool.map(_worker, specs)
    return [r for part in results for r in part]


# ------------------------------------------------------------- Elo


def elo_diff(score: float, n: int) -> tuple[float, float]:
    """Elo difference for a mean score, with a 95 % half-width (normal approx)."""
    p = min(max(score, 1e-3), 1 - 1e-3)
    diff = -400 * math.log10(1 / p - 1)
    se = math.sqrt(p * (1 - p) / max(n, 1))
    dp = 400 / math.log(10) / (p * (1 - p))
    return diff, 1.96 * se * dp


def elo_mle(levels: list[tuple[float, float, int]]) -> tuple[float, float, float]:
    """Maximum-likelihood rating from (opponent_elo, total_score, games) per level.

    Returns (elo, low, high) with a 95 % likelihood-ratio interval.
    """
    grid = np.arange(0, 4000.5, 1.0)
    ll = np.zeros_like(grid)
    for opp, s, n in levels:
        p = 1 / (1 + 10 ** ((opp - grid) / 400))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        ll += s * np.log(p) + (n - s) * np.log(1 - p)
    i = int(ll.argmax())
    inside = grid[ll >= ll[i] - 1.92]
    return float(grid[i]), float(inside.min()), float(inside.max())


def main() -> None:
    ap = argparse.ArgumentParser(description="Play matches and estimate Elo.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lad = sub.add_parser("ladder", help="network vs Stockfish at several UCI_Elo levels")
    lad.add_argument("ckpt")
    lad.add_argument("--stockfish", default="tools/stockfish/stockfish-linux-x86-64-universal")
    lad.add_argument("--elos", type=int, nargs="*", default=[3190])
    lad.add_argument("--anchor", action="append", default=[], metavar="PATH=ELO",
                     help="full-strength UCI engine with a known rating (e.g. CCRL), repeatable")
    # UCI_Elo is calibrated at 120s+1s, which is about 2-3 s per move.
    lad.add_argument("--movetime", type=float, default=2.0, help="engine seconds per move")
    # workers x concurrent Stockfish processes think at once; keep it under the core
    # count or the wall-clock movetime gets less CPU and the Elo reads high.
    lad.add_argument("--concurrent", type=int, default=4, help="games per worker played at once")
    arena = sub.add_parser("arena", help="checkpoint A vs checkpoint B")
    arena.add_argument("a")
    arena.add_argument("b")
    arena.add_argument("--b-playouts", type=int)
    arena.add_argument("--concurrent", type=int, default=16, help="games per worker played at once")
    for p in (lad, arena):
        p.add_argument("--playouts", type=int, default=400)
        p.add_argument("--games", type=int, default=40)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--device", default="cuda")
        p.add_argument("--pgn", help="append games to this PGN file")
    args = ap.parse_args()

    pgns: list[str] = []
    t0 = time.time()
    log.quiet()
    log.header(f"castle-match {args.cmd}", [(k, v) for k, v in vars(args).items() if v is not None])
    summ: list[tuple[str, object]] = []
    if args.cmd == "ladder":
        levels = []
        opps = [(f"Stockfish {e}", args.stockfish, e, False) for e in args.elos]
        for a in args.anchor:
            path, _, elo = a.rpartition("=")
            opps.append((f"{Path(path).name} ({elo})", path, int(elo), True))
        for _, path, _, _ in opps:
            if not Path(path).is_file():
                raise SystemExit(f"engine not found: {path}")
        for label, path, elo, full in opps:
            spec = MatchSpec(args.ckpt, args.playouts, b_elo=elo, stockfish=path, b_full=full,
                             sf_movetime=args.movetime, device=args.device,
                             concurrent=args.concurrent)
            res = run_match(spec, args.games, args.workers)
            s = sum(r for r, _ in res)
            pgns += [g for _, g in res]
            d, ci = elo_diff(s / len(res), len(res))
            line = f"{s}/{len(res)} ({100 * s / len(res):.1f} %) -> {elo + d:.0f} +/- {ci:.0f}"
            print(f"vs {label}: {line}", flush=True)
            summ.append((f"vs {label}", line))
            levels.append((float(elo), s, len(res)))
        e, lo, hi = elo_mle(levels)
        summ.append(("pooled Elo", f"{e:.0f} (95 % {lo:.0f}..{hi:.0f})"))
    else:
        spec = MatchSpec(args.a, args.playouts, b_ckpt=args.b, b_playouts=args.b_playouts or args.playouts,
                         device=args.device, concurrent=args.concurrent)
        res = run_match(spec, args.games, args.workers)
        s = sum(r for r, _ in res)
        pgns += [g for _, g in res]
        d, ci = elo_diff(s / len(res), len(res))
        summ.append(("A vs B", f"{s}/{len(res)} ({100 * s / len(res):.1f} %), Elo diff {d:+.0f} +/- {ci:.0f}"))
    if args.pgn:
        with open(args.pgn, "a") as f:
            f.write("\n\n".join(pgns) + "\n\n")
        summ.append(("pgn", args.pgn))
    summ.append(("wall time", log.dur(time.time() - t0)))
    log.summary("match complete", summ)


if __name__ == "__main__":
    main()
