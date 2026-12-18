"""Matches: the network against Stockfish at fixed Elo (ladder) or against
another checkpoint (arena / gating). Games run in parallel worker processes,
each with its own copy of the network on the GPU.
"""

from __future__ import annotations

import argparse
import math
import os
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
from .search import Budget, MAX_PLAYOUTS, MIN_PLAYOUTS

logger = log.get(__name__)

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
        self.nodes = 0  # searched nodes and seconds, summed over moves (engine speed check)
        self.secs = 0.0

    def move(self, board: chess.Board) -> chess.Move:
        res = self.engine.play(board, self.limit, info=chess.engine.INFO_BASIC)
        mv = res.move
        assert mv is not None
        self.nodes += int(res.info.get("nodes", 0))
        self.secs += float(res.info.get("time", 0.0))
        return chess.Move.from_uci(mv.uci())

    def close(self) -> None:
        self.engine.quit()


# ------------------------------------------------------------- parallel runner


@dataclass
class MatchSpec:
    """`a` is always our network; `b` is a checkpoint path or a Stockfish Elo."""

    a_ckpt: str
    a_budget: Budget
    b_ckpt: str | None = None
    b_budget: Budget = Budget.fixed(0)
    a_policy_temp: float = 1.0
    b_policy_temp: float = 1.0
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


@dataclass
class MatchResult:
    games: list[tuple[float, str]]  # (A's score, PGN) per game
    playouts: dict[bool, list[int]]  # is_a -> [total new root visits, searched moves]
    engine: list[float] = field(default_factory=lambda: [0.0, 0.0])  # UCI engine [nodes, seconds]

    def engine_nps(self) -> float:
        return self.engine[0] / self.engine[1] if self.engine[1] else 0.0

    def mean_playouts(self, is_a: bool) -> float:
        total, moves = self.playouts[is_a]
        return total / max(moves, 1)

    def score(self) -> float:
        return sum(r for r, _ in self.games) / max(len(self.games), 1)


def _worker(spec: MatchSpec) -> MatchResult:
    """Play spec.games, up to spec.concurrent at once.

    Every tree of one network is searched in one batched `run`, so the GPU sees
    batches of games x leaves instead of one game's leaves; Stockfish moves of
    all games run in parallel threads (one engine per slot).
    """
    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    from .model import load_checkpoint
    from .search import MCTS, Evaluator, SearchConfig, run

    evs = {True: Evaluator(load_checkpoint(spec.a_ckpt, "cpu")[0], spec.device)}
    if spec.b_ckpt == spec.a_ckpt:
        evs[False] = evs[True]  # same weights (e.g. a search-setting sweep): one GPU copy
    elif spec.b_ckpt:
        evs[False] = Evaluator(load_checkpoint(spec.b_ckpt, "cpu")[0], spec.device)
    else:
        assert spec.stockfish, "need a stockfish path"
    budgets = {True: spec.a_budget, False: spec.b_budget}
    cfgs = {True: SearchConfig(leaves_per_step=8, policy_temp=spec.a_policy_temp),
            False: SearchConfig(leaves_per_step=8, policy_temp=spec.b_policy_temp)}
    spent: dict[bool, list[int]] = {True: [0, 0], False: [0, 0]}
    names = {True: "A:" + Path(spec.a_ckpt).stem,
             False: "B:" + Path(spec.b_ckpt).stem if spec.b_ckpt
             else f"{Path(spec.stockfish or '').name}@{spec.b_elo}" if spec.b_full else f"sf{spec.b_elo}"}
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

    # Engine moves run as futures, so the network searches the games on its turn
    # while the engines think on the others. A game's board is only touched by the
    # main thread while it has no engine move in flight.
    thinking: dict[int, Future[chess.Move]] = {}  # schedule index -> engine move in flight

    try:
        while todo or live:
            free = sorted(set(range(conc)) - {g.slot for g in live.values()})
            while todo and free:
                i, (opening, a_white) = todo.pop()
                b = chess.Board()
                for u in opening.split():
                    b.push_uci(u)
                live[i] = _Live(b, a_white, free.pop())
            for i in [i for i, f in thinking.items() if f.done()]:
                push(live[i], thinking.pop(i).result())
            searched = False
            for is_a, ev in evs.items():
                mine = [g for g in live.values()
                        if not over(g) and (g.board.turn == chess.WHITE) == (g.a_white == is_a)]
                if not mine:
                    continue
                searched = True
                for g in mine:
                    if is_a not in g.trees:
                        g.trees[is_a] = MCTS(g.board, cfgs[is_a], ev)
                counts = run([g.trees[is_a] for g in mine], ev, budgets[is_a])
                spent[is_a][0] += sum(counts)
                spent[is_a][1] += len(counts)
                for g in mine:
                    push(g, g.trees[is_a].best_move())
            if engines:
                for i, g in live.items():
                    if i not in thinking and not over(g) and (g.board.turn == chess.WHITE) != g.a_white:
                        thinking[i] = pool.submit(engines[g.slot].move, g.board.copy())
                if thinking and not searched:
                    wait(thinking.values(), return_when=FIRST_COMPLETED)
            for i, g in list(live.items()):
                if i in thinking or not over(g):
                    continue
                game = chess.pgn.Game.from_board(g.board)
                game.headers["White"], game.headers["Black"] = (
                    (names[True], names[False]) if g.a_white else (names[False], names[True]))
                r = g.board.result(claim_draw=True) if g.board.is_game_over(claim_draw=True) else "1/2-1/2"
                game.headers["Result"] = r
                score = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
                out[i] = (score if g.a_white else 1 - score, str(game))
                log.tick(out[i][0])
                del live[i]
    finally:
        pool.shutdown(cancel_futures=True)
        for e in engines:
            e.close()
    return MatchResult([out[i] for i in sorted(out)], spent,
                       [float(sum(e.nodes for e in engines)), sum(e.secs for e in engines)])


def physical_cores() -> int:
    """Physical cores (SMT siblings counted once); the logical count off Linux."""
    sib = {p.read_text().strip() for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_cpus_list")}
    return len(sib) or os.cpu_count() or 1


def run_match(base: MatchSpec, n_games: int, workers: int, seed: int = 0, desc: str = "match") -> MatchResult:
    rng = random.Random(seed)
    openings = OPENINGS[:]
    rng.shuffle(openings)
    schedule = [(openings[(i // 2) % len(openings)], i % 2 == 0) for i in range(n_games)]
    specs = []
    for w in range(workers):
        part = schedule[w::workers]
        if part:
            specs.append(MatchSpec(**{**base.__dict__, "games": part}))
    parts: list[MatchResult] = log.pool_map(_worker, specs, n_games, desc, score=True)
    spent = {side: [sum(p.playouts[side][i] for p in parts) for i in (0, 1)] for side in (True, False)}
    engine = [sum(p.engine[i] for p in parts) for i in (0, 1)]
    return MatchResult([g for p in parts for g in p.games], spent, engine)


# ------------------------------------------------------------- Elo


def elo_diff(scores: list[float]) -> tuple[float, float]:
    """Elo difference for per-game scores (1, 0.5, 0), with a 95 % half-width (normal approx).

    The variance comes from the games, not p(1 - p): that treats every game as decisive, and
    at the ~50 % draw rate of self-play gates it overstates the interval by about 1.4x.
    """
    n = max(len(scores), 1)
    score = sum(scores) / n
    p = min(max(score, 1e-3), 1 - 1e-3)
    diff = -400 * math.log10(1 / p - 1)
    se = math.sqrt(max(sum(s * s for s in scores) / n - score * score, 0.0) / n)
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


def _budget(playouts: int, args: argparse.Namespace) -> Budget:
    if not args.adaptive:
        return Budget.fixed(playouts)
    return Budget.adaptive_playouts(playouts, args.min_playouts, args.max_playouts)


def _report(res: MatchResult, label: str) -> tuple[str, str]:
    n = len(res.games)
    s = sum(r for r, _ in res.games)
    d, ci = elo_diff([r for r, _ in res.games])
    return label, (f"{s}/{n} ({100 * s / n:.1f} %), Elo diff {d:+.0f} +/- {ci:.0f}, "
                   f"playouts/move {res.mean_playouts(True):.0f} vs {res.mean_playouts(False):.0f}")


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
    lad.add_argument("--policy-temp", type=float, default=1.0)
    arena = sub.add_parser("arena", help="checkpoint A vs checkpoint B (default: v2 vs v1 supervised)")
    arena.add_argument("a", nargs="?", default="checkpoints/v2/sup_250k.pt")
    arena.add_argument("b", nargs="?", default="checkpoints/v1/sup_200k.pt")
    arena.add_argument("--b-playouts", type=int)
    arena.add_argument("--policy-temp", type=float, default=1.0, help="A's policy temperature")
    arena.add_argument("--b-policy-temp", type=float, help="B's policy temperature (default: A's)")
    arena.add_argument("--concurrent", type=int, default=16, help="games per worker played at once")
    sweep = sub.add_parser("sweep", help="policy temperature sweep: each temperature vs a baseline, same checkpoint")
    sweep.add_argument("ckpt")
    # Leela searches with a policy softmax temperature above 1 (1.359 by default, 1.45 in its test80 run).
    sweep.add_argument("--temps", type=float, nargs="+", default=[1.2, 1.4, 1.6])
    sweep.add_argument("--baseline", type=float, default=1.0)
    sweep.add_argument("--concurrent", type=int, default=16, help="games per worker played at once")
    for p in (lad, arena, sweep):
        log.add_args(p)
        p.add_argument("--playouts", type=int, default=400, help="playouts per move (the base when --adaptive)")
        p.add_argument("--adaptive", action="store_true",
                       help="adaptive search: early stop from --min-playouts, extensions up to --max-playouts")
        p.add_argument("--min-playouts", type=int, default=MIN_PLAYOUTS)
        p.add_argument("--max-playouts", type=int, default=MAX_PLAYOUTS)
        p.add_argument("--games", type=int, default=200 if p is sweep else 40)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--device", default="cuda")
        p.add_argument("--pgn", help="append games to this PGN file")
    args = ap.parse_args()

    pgns: list[str] = []
    t0 = time.time()
    log.setup(args.log_file)
    log.header(f"castle-match {args.cmd}", [(k, v) for k, v in vars(args).items() if v is not None])
    summ: list[tuple[str, object]] = []
    budget = _budget(args.playouts, args)
    if args.cmd == "ladder":
        levels = []
        opps = [(f"Stockfish {e}", args.stockfish, e, False) for e in args.elos]
        for a in args.anchor:
            path, _, elo = a.rpartition("=")
            opps.append((f"{Path(path).name} ({elo})", path, int(elo), True))
        for _, path, _, _ in opps:
            if not Path(path).is_file():
                raise SystemExit(f"engine not found: {path}")
        cores, busy = physical_cores(), args.workers * args.concurrent + args.workers
        if busy > cores:
            logger.warning("%d engines + %d workers on %d physical cores; the engines get less CPU per "
                           "movetime and the Elo reads high. Compare the engine kn/s below with a solo run.",
                           args.workers * args.concurrent, args.workers, cores)
        for label, path, elo, full in opps:
            spec = MatchSpec(args.ckpt, budget, a_policy_temp=args.policy_temp, b_elo=elo, stockfish=path,
                             b_full=full, sf_movetime=args.movetime, device=args.device,
                             concurrent=args.concurrent)
            res = run_match(spec, args.games, args.workers, desc=f"vs {label}")
            s = sum(r for r, _ in res.games)
            pgns += [g for _, g in res.games]
            d, ci = elo_diff([r for r, _ in res.games])
            line = (f"{s}/{len(res.games)} ({100 * s / len(res.games):.1f} %) -> {elo + d:.0f} +/- {ci:.0f}, "
                    f"playouts/move {res.mean_playouts(True):.0f}, engine {res.engine_nps() / 1e3:.0f} kn/s")
            logger.info("vs %s: %s", label, line)
            summ.append((f"vs {label}", line))
            levels.append((float(elo), s, len(res.games)))
        e, lo, hi = elo_mle(levels)
        summ.append(("pooled Elo", f"{e:.0f} (95 % {lo:.0f}..{hi:.0f})"))
    elif args.cmd == "arena":
        b_budget = _budget(args.b_playouts or args.playouts, args)
        b_temp = args.policy_temp if args.b_policy_temp is None else args.b_policy_temp
        spec = MatchSpec(args.a, budget, b_ckpt=args.b, b_budget=b_budget, a_policy_temp=args.policy_temp,
                         b_policy_temp=b_temp, device=args.device, concurrent=args.concurrent)
        res = run_match(spec, args.games, args.workers, desc=f"{Path(args.a).stem} vs {Path(args.b).stem}")
        pgns += [g for _, g in res.games]
        summ.append(_report(res, "A vs B"))
    else:
        best = (0.0, args.baseline)
        for temp in args.temps:
            spec = MatchSpec(args.ckpt, budget, b_ckpt=args.ckpt, b_budget=budget, a_policy_temp=temp,
                             b_policy_temp=args.baseline, device=args.device, concurrent=args.concurrent)
            res = run_match(spec, args.games, args.workers, desc=f"temp {temp:g} vs {args.baseline:g}")
            pgns += [g for _, g in res.games]
            label, line = _report(res, f"temp {temp:g} vs {args.baseline:g}")
            logger.info("%s: %s", label, line)
            summ.append((label, line))
            d, ci = elo_diff([r for r, _ in res.games])
            if d - ci > best[0]:  # only a significant gain beats the baseline
                best = (d - ci, temp)
        why = ("no temperature beat the baseline significantly" if best[1] == args.baseline
               else "gain significant at 95 %")
        summ.append(("recommendation", f"PolicyTemp {best[1]:g} ({why})"))
    if args.pgn:
        with open(args.pgn, "a") as f:
            f.write("\n\n".join(pgns) + "\n\n")
        summ.append(("pgn", args.pgn))
    summ.append(("wall time", log.dur(time.time() - t0)))
    log.summary("match complete", summ)


if __name__ == "__main__":
    main()
