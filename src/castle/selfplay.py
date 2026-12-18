"""Self-play generation and the reinforcement-learning loop.

Each worker process runs `concurrent` games at once and searches all of them
in one batched MCTS step. Playout-cap randomisation (KataGo): a fraction of
moves get a full search and are recorded as training targets, the rest get a
fast search without noise and are not recorded. Full searches always spend
their whole budget so every target has the same quality; fast searches past
the sampling plies stop once no other move can overtake the best one.

`loop`: generate with the current best net -> label values with Stockfish ->
train on the replay window -> gate the candidate against the best -> promote
unless it is significantly worse; stop if the anchor match against the initial
net shows a significant loss.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import chess
import numpy as np

from . import log
from .data import MAX_PLAN, _empty_sample, future_labels
from .encode import legal_padded
from .model import CKPT_DIR

logger = log.get(__name__)

POLICY_TOPK = 48


@dataclass
class SelfPlayConfig:
    concurrent: int = 64  # games searched together per worker
    playouts_full: int = 400
    playouts_fast: int = 100
    p_full: float = 0.25
    temp_plies: int = 30  # sample moves proportional to visits for this many plies
    temperature: float = 1.0
    resign_q: float = -0.95  # resign when the side to move's root value is below this
    resign_disable_frac: float = 0.1  # play these games out to check false resignations
    max_plies: int = 400
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    policy_temp: float = 1.0  # softmax temperature on the priors (castle-match sweep recommends one)
    leaves_per_step: int = 2
    chunk_games: int = 32
    pipeline: bool = False  # overlap CPU tree work with device batches in one process
    openings: list[str] = field(default_factory=list)  # optional FENs or UCI lines to start from


@dataclass
class _Game:
    tree: Any
    resign_ok: bool
    slot: int  # board position in the live view, inherited by the next game
    records: list[dict[str, Any]] = field(default_factory=list)
    result: float | None = None  # from white's perspective: 1, 0.5, 0
    would_resign: chess.Color | None = None  # side that would have resigned (resign disabled)
    adjudicated: bool = False  # ended by resignation or the ply cap, so plies-to-end is unknown


def _start_board(cfg: SelfPlayConfig, rng: random.Random) -> chess.Board:
    if not cfg.openings:
        return chess.Board()
    line = rng.choice(cfg.openings)
    if "/" in line:
        return chess.Board(line)
    b = chess.Board()
    for u in line.split():
        b.push_uci(u)
    return b


def _finish(g: _Game, final: chess.Board) -> list[dict[str, Any]]:
    """Turn a finished game's records into training samples."""
    assert g.result is not None
    moves = final.move_stack
    total = len(moves)
    out = []
    for r in g.records:
        ply, board = r["ply"], r["board"]
        s = _empty_sample()
        z = g.result if board.turn == chess.WHITE else 1 - g.result
        s["wdl"] = np.array([1.0, 0, 0] if z == 1 else [0, 0, 1.0] if z == 0 else [0, 1.0, 0], np.float32)
        s["q"] = r["q"]
        s["ml"] = np.float32(-1 if g.adjudicated else total - ply)  # -1 is masked out of the loss
        future_labels(board, moves[ply:ply + MAX_PLAN], s)
        s.update(sq=r["sq"], glob=r["glob"], legal=r["legal"], pol_idx=r["pol_idx"], pol_p=r["pol_p"], fen=r["fen"])
        out.append(s)
    return out


def _write_chunk(samples: list[dict[str, Any]], path: Path) -> None:
    arr: dict[str, Any] = {
        "sq": np.stack([s["sq"] for s in samples]),
        "glob": np.stack([s["glob"] for s in samples]),
        "legal": np.stack([s["legal"] for s in samples]),
        "pol_idx": np.stack([s["pol_idx"] for s in samples]).astype(np.int16),
        "pol_p": np.stack([s["pol_p"] for s in samples]).astype(np.float16),
        "wdl": np.stack([s["wdl"] for s in samples]).astype(np.float32),
        "q": np.stack([s["q"] for s in samples]).astype(np.float32),
        "ml": np.array([s["ml"] for s in samples], np.float32),
        "opp": np.array([s["opp"] for s in samples], np.int16),
        "threat": np.stack([s["threat"] for s in samples]).astype(np.uint8),
        "threat_valid": np.array([s["threat_valid"] for s in samples], np.uint8),
        "pv": np.stack([s["pv"] for s in samples]).astype(np.int16),
        "fen": np.array([s["fen"] for s in samples]),  # for Stockfish value labels
    }
    _save_npz(arr, path)


def _save_npz(arr: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")  # must not match the buffer's *.npz glob
    with open(tmp, "wb") as f:  # a file handle stops np.savez from appending ".npz"
        np.savez(f, **arr)
    tmp.replace(path)


LIVE_BOARDS = 12  # boards per worker written to the live view; the rest cost fen()/wdl work for nothing
LIVE_EVERY = 1.0  # seconds between snapshots


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    tmp.replace(path)


def _live_snapshot(games: list[_Game], recent: list[dict[str, Any]], stats: dict[str, float], n_games: int,
                   elapsed: float, tag: str) -> dict[str, Any]:
    boards = []
    for g in sorted(games, key=lambda g: g.slot)[:LIVE_BOARDS]:
        b = g.tree.board
        wdl = g.tree.root_wdl()
        q = float(wdl[0] - wdl[2])
        boards.append({"slot": g.slot, "fen": b.fen(), "last": b.peek().uci() if b.move_stack else None,
                       "ply": b.ply(), "q": round(q if b.turn == chess.WHITE else -q, 3)})
    return {"tag": tag, "done": int(stats["games"]), "total": n_games,
            "per_min": round(stats["games"] / max(elapsed, 1e-9) * 60, 2), "boards": boards, "recent": recent}


def generate(ckpt: str, out_dir: str, n_games: int, cfg: SelfPlayConfig, seed: int, tag: str,
             device: str = "cuda", live_file: str | None = None) -> dict[str, float]:
    """Play `n_games` self-play games, writing .npz chunks to `out_dir`.

    With `live_file`, a JSON snapshot of every running board is written there
    (atomically, at most 1x/s) for the live web view.
    """
    from .model import load_checkpoint
    from .search import MCTS, Budget, Evaluator, SearchConfig, run

    rng = random.Random(seed)
    np.random.seed(seed)
    model, _ = load_checkpoint(ckpt, "cpu")
    ev = Evaluator(model, device)
    full_cfg = SearchConfig(dirichlet_alpha=cfg.dirichlet_alpha, dirichlet_eps=cfg.dirichlet_eps,
                            leaves_per_step=cfg.leaves_per_step, policy_temp=cfg.policy_temp)
    fast_cfg = SearchConfig(leaves_per_step=cfg.leaves_per_step, policy_temp=cfg.policy_temp)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def new_game(slot: int) -> _Game:
        return _Game(MCTS(_start_board(cfg, rng), full_cfg, ev), rng.random() >= cfg.resign_disable_frac, slot)

    started = min(cfg.concurrent, n_games)
    games = [new_game(i) for i in range(started)]
    recent: list[dict[str, Any]] = []  # last finished games, for the live view
    last_live = 0.0
    done_samples: list[dict[str, Any]] = []
    stats: dict[str, float] = {k: 0 for k in ("games", "white", "draw", "black", "plies", "positions",
                                              "resigned", "would_resign", "false_resign")}
    chunk_id = finished_in_chunk = 0
    t0 = time.time()

    full_budget = Budget.fixed(cfg.playouts_full)
    fast_sampled = Budget.fixed(cfg.playouts_fast)  # the visit distribution is sampled from: keep it whole
    fast_greedy = Budget.pruned(cfg.playouts_fast)

    while games:
        # A forced move needs no search (every budget stops at once) and its trivial
        # policy target is not worth recording.
        forced = [g.tree.board.legal_moves.count() == 1 for g in games]
        full = [rng.random() < cfg.p_full and not fc for fc in forced]
        for g, f in zip(games, full):
            g.tree.cfg = full_cfg if f else fast_cfg
        run([g.tree for g in games], ev,
            [full_budget if f else fast_sampled if g.tree.board.ply() < cfg.temp_plies else fast_greedy
             for g, f in zip(games, full)], pipeline=cfg.pipeline)

        still: list[_Game] = []
        for g, f in zip(games, full):
            t = g.tree
            board = t.board
            wdl = t.root_wdl()
            q = float(wdl[0] - wdl[2])
            if f and t.expanded:
                N = t.visits()
                top = np.argsort(-N)[:POLICY_TOPK]
                top = top[N[top] > 0]
                sq, glob, idx = t.tree.root_features()
                pol_idx = np.full(POLICY_TOPK, -1, np.int16)
                pol_p = np.zeros(POLICY_TOPK, np.float32)
                pol_idx[: len(top)] = idx[top]
                pol_p[: len(top)] = N[top] / N[top].sum()
                g.records.append({"ply": len(board.move_stack), "board": board.copy(stack=False), "fen": board.fen(),
                                  "sq": sq, "glob": glob, "legal": legal_padded(idx),
                                  "pol_idx": pol_idx, "pol_p": pol_p, "q": wdl.astype(np.float32)})

            # Only full searches decide resignation: fast-search values are too noisy.
            if f and q < cfg.resign_q and g.result is None:
                if g.resign_ok:
                    g.result = 0.0 if board.turn == chess.WHITE else 1.0
                    g.adjudicated = True
                    stats["resigned"] += 1
                elif g.would_resign is None:
                    g.would_resign = board.turn
            if g.result is None:
                ply = board.ply()
                temp = cfg.temperature if ply < cfg.temp_plies else 0.0
                t.advance(t.best_move(temp))
                # Draw on an actual threefold or 50-move count. claim_draw=True would also
                # end the game when a draw could be claimed by a move not yet played.
                b = t.board
                end = b.outcome()
                if end is not None or b.is_repetition(3) or b.halfmove_clock >= 100:
                    g.result = 0.5 if end is None or end.winner is None else float(end.winner)
                elif t.board.ply() >= cfg.max_plies:
                    g.result = 0.5
                    g.adjudicated = True
            if g.result is None:
                still.append(g)
                continue

            # Game over.
            if g.would_resign is not None:
                stats["would_resign"] += 1
                loser_white = g.would_resign == chess.WHITE
                if (loser_white and g.result != 0.0) or (not loser_white and g.result != 1.0):
                    stats["false_resign"] += 1
            done_samples.extend(_finish(g, t.board))
            stats["games"] += 1
            stats["plies"] += len(t.board.move_stack)
            key = {1.0: "white", 0.5: "draw", 0.0: "black"}[g.result]
            stats[key] += 1
            finished_in_chunk += 1
            log.tick()
            recent = [{"result": {1.0: "1-0", 0.5: "1/2", 0.0: "0-1"}[g.result],
                       "plies": len(t.board.move_stack)}, *recent[:19]]
            if finished_in_chunk >= cfg.chunk_games and done_samples:
                _write_chunk(done_samples, out / f"{tag}_{chunk_id:04d}.npz")
                stats["positions"] += len(done_samples)
                chunk_id, finished_in_chunk, done_samples = chunk_id + 1, 0, []
            if started < n_games:
                still.append(new_game(g.slot))
                started += 1
        games = still
        if live_file and time.time() - last_live > LIVE_EVERY:
            last_live = time.time()
            _write_json(Path(live_file), _live_snapshot(games, recent, stats, n_games, last_live - t0, tag))

    if live_file:  # final state, the throttle may have skipped it
        _write_json(Path(live_file), _live_snapshot([], recent, stats, n_games, time.time() - t0, tag))
    if done_samples:
        _write_chunk(done_samples, out / f"{tag}_{chunk_id:04d}.npz")
        stats["positions"] += len(done_samples)
    return stats


def _gen_worker(job: tuple[str, str, int, dict[str, Any], int, str, str, str | None]) -> dict[str, float]:
    ckpt, out_dir, n, cfg, seed, tag, device, live_file = job
    return generate(ckpt, out_dir, n, SelfPlayConfig(**cfg), seed, tag, device, live_file)


def generate_parallel(ckpt: str, out_dir: str, n_games: int, workers: int, cfg: SelfPlayConfig,
                      tag: str, device: str = "cuda", live_dir: Path | None = None) -> dict[str, float]:
    per = [n_games // workers + (1 if i < n_games % workers else 0) for i in range(workers)]
    seed0 = int(time.time())
    if live_dir:
        live_dir.mkdir(parents=True, exist_ok=True)
        for f in live_dir.glob("w*.json"):
            f.unlink()
    jobs = [(ckpt, out_dir, n, asdict(cfg), seed0 + i, f"{tag}_w{i}", device,
             str(live_dir / f"w{i}.json") if live_dir else None)
            for i, n in enumerate(per) if n > 0]
    parts = log.pool_map(_gen_worker, jobs, n_games, f"self-play {tag}")
    total: dict[str, float] = {}
    for p in parts:
        for k, v in p.items():
            total[k] = total.get(k, 0) + v
    return total


def label_values(files: list[Path], stockfish: str, nodes: int, threads: int) -> None:
    """Replace the chunks' game-result value targets with Stockfish evaluations, in place.

    About 1k games a generation are far too few to learn values from outcomes. In the first
    loop the RL net predicted held-out game results no better than the supervised net while
    its WDL drifted 50 % further from Stockfish's labels, and it lost about 100 Elo in 6
    generations. Self-play still chooses the positions and the policy targets; Stockfish labels
    them as in the supervised data (same cp -> WDL model), DAgger-style.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import chess.engine

    from .data import LabelConfig, encode_score, score_to_wdl

    lc = LabelConfig()
    chunks = [dict(np.load(f)) for f in files]
    fens = [str(f) for c in chunks for f in c["fen"]]
    wdl = np.empty((len(fens), 3), np.float32)
    lock = threading.Lock()

    with log.Bar("stockfish labels", len(fens), "pos") as bar:
        def work(t: int) -> None:
            eng = chess.engine.SimpleEngine.popen_uci(stockfish)
            try:
                eng.configure({"Threads": 1, "Hash": 32})
                for i in range(t, len(fens), threads):
                    b = chess.Board(fens[i])
                    s = eng.analyse(b, chess.engine.Limit(nodes=nodes))["score"].pov(b.turn)
                    wdl[i] = score_to_wdl(encode_score(s.score(), s.mate()), lc)
                    with lock:
                        bar.advance()
            finally:
                eng.quit()

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(work, range(threads)))  # list() re-raises worker errors

    off = 0
    for f, c in zip(files, chunks):
        n = len(c["fen"])
        c["wdl"] = wdl[off:off + n]
        off += n
        _save_npz(c, f)


# ------------------------------------------------------------- RL loop


def rl_loop(args: argparse.Namespace) -> None:
    from . import train as train_mod
    from .match import OPENINGS, MatchSpec, elo_diff, run_match
    from .search import Budget

    work = Path(args.work)
    buf, tdir = work / "buffer", work / "train"
    buf.mkdir(parents=True, exist_ok=True)
    best = work / "best.pt"
    if not best.exists():
        shutil.copy(args.init, best)
    state_f = work / "state.json"
    fresh: dict[str, Any] = {"gen": 0, "promotions": 0, "history": []}
    state: dict[str, Any] = json.loads(state_f.read_text()) if state_f.exists() else fresh
    cfg = _sp_config(args)
    if args.sf_nodes and not Path(args.stockfish).is_file():
        raise SystemExit(f"Stockfish not found at {args.stockfish} (see COMMANDS.md step 2), "
                         "or pass --sf-nodes 0 to train values on game results")
    live = _start_watch(args, work)
    if args.gate_games > 2 * len(OPENINGS):
        logger.warning("--gate-games %d > 2 x %d openings: deterministic gate games will repeat",
                       args.gate_games, len(OPENINGS))

    def phase(name: str, gen: int) -> None:
        if live:
            _write_json(live / "status.json", {"phase": name, "gen": gen, "since": time.time(),
                                               "promotions": state["promotions"],
                                               "history": state.get("history", [])[-12:]})

    for _ in range(args.generations):
        gen = state["gen"]
        cfg.resign_q = state.get("resign_q", cfg.resign_q)
        if state.get("selfplay_done") == gen:  # interrupted after self-play: reuse its chunks
            logger.info("generation %d: self-play already done, resuming at training", gen)
            stats = state["selfplay_stats"]
        else:
            logger.info("generation %d: self-play %d games", gen, args.games)
            phase("self-play", gen)
            stats = generate_parallel(str(best), str(buf), args.games, args.workers, cfg, f"g{gen:04d}",
                                      args.device, live)
            state.update(selfplay_done=gen, selfplay_stats={k: float(v) for k, v in stats.items()})
            _calibrate_resign(state, stats, cfg.resign_q)
            _write_json(state_f, state)
        if args.sf_nodes and state.get("label_done") != gen:  # rerun after Ctrl+C relabels the whole generation
            phase("labelling", gen)
            label_values(sorted(buf.glob(f"g{gen:04d}_*.npz")), args.stockfish, args.sf_nodes, args.sf_threads)
            state["label_done"] = gen
            _write_json(state_f, state)
        phase("training", gen)

        # Step target for this generation, fixed once so a rerun after Ctrl+C neither
        # trains twice nor skips training. Derived from the checkpoint's own step, so it
        # stays right if train/ was reset.
        latest = tdir / "latest.pt"
        mix = _mix_at(args, gen)
        if state.get("train_gen") != gen:
            sp_frac = mix if args.data else 1.0
            new = max(1, math.ceil(stats["positions"] * args.reuse / (args.batch * sp_frac)))
            state.update(train_gen=gen, train_target=_ckpt_step(latest) + new)
            _write_json(state_f, state)
        targs = ["--buffer", str(buf), "--out", str(tdir), "--steps", str(state["train_target"]),
                 "--window", str(args.window), "--batch", str(args.batch), "--accum", "1", "--lr", str(args.lr),
                 "--warmup", str(args.warmup), "--decay-frac", "0", "--q-ratio", str(args.q_ratio),
                 "--eval-every", str(10**9),
                 "--save-every", str(10**9), "--workers", str(args.train_workers),
                 "--device", args.device]  # saves once, at the target step
        if args.log_file:
            targs += ["--log-file", args.log_file]
        targs += ["--data", args.data or "", "--mix", str(mix),
                  "--compile" if args.compile else "--no-compile"]
        targs += ["--resume", str(latest)] if latest.exists() else ["--init", str(best), *_model_flags(best)]
        # Train in a child process: its exit returns all GPU memory (compile/CUDA-graph
        # pools, allocator cache) before the gate spawns its workers. Executor, not Pool:
        # Pool workers are daemonic and cannot start DataLoader workers.
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
            candidate = ex.submit(train_mod.train, train_mod.parser().parse_args(targs)).result()

        # Gating only guards against regressions: the candidate is promoted unless its
        # 95 % interval lies entirely below 0 Elo. A "must beat by 55 %" gate needs about
        # +35 Elo per generation and kept the old loop at its first network (0 of 13).
        phase("gating", gen)
        score: float | None = None
        promoted = True
        if args.gate_games:
            gate = Budget.fixed(args.gate_playouts)
            spec = MatchSpec(str(candidate), gate, b_ckpt=str(best), b_budget=gate, device=args.device,
                             concurrent=math.ceil(args.gate_games / args.workers))  # all games at once
            res = run_match(spec, args.gate_games, args.workers, seed=gen, desc=f"gate g{gen:04d}")
            score = res.score()
            elo, hw = elo_diff([r for r, _ in res.games])
            promoted = elo + hw >= 0
            logger.info("gate: candidate scored %.1f %% (Elo %+.0f +/- %.0f) -> %s", 100 * score, elo, hw,
                        "PROMOTED" if promoted else "kept best (significantly worse)")
        if not promoted:
            _reset_weights(candidate, best)
        if promoted:
            shutil.copy(candidate, work / f"best_g{gen:04d}.pt")
            shutil.copy(candidate, best.with_suffix(".tmp"))
            best.with_suffix(".tmp").replace(best)  # atomic: Ctrl+C never leaves a half-written best.pt
            state["promotions"] += 1
        anchor = _anchor(args, best, gen)
        state["gen"] = gen + 1
        state.setdefault("history", []).append({"gen": gen, "gate_score": score, "promoted": promoted,
                                                "anchor_score": anchor and anchor[0],
                                                **{k: float(v) for k, v in stats.items()}})
        _write_json(state_f, state)
        logger.info("gen %d stats: %s", gen, ", ".join(f"{k}={v:g}" for k, v in stats.items()))
        # The gate passes anything not clearly worse than its neighbour, so small losses can
        # add up over generations. The anchor sees the sum: stop instead of burning hours.
        if anchor and anchor[1] < 0:
            logger.error("anchor: best.pt is significantly weaker than %s, stopping. Rerunning resumes "
                         "the loop as is; change the recipe (or start a new --work) first.", args.init)
            break

    log.summary("self-play loop complete", [
        ("generations", f"{state['gen']} total, {state['promotions']} promoted"),
        *[(f"gen {h['gen']}", ("no gate" if h["gate_score"] is None else f"gate {100 * h['gate_score']:.1f} %")
           + f" -> {'promoted' if h['promoted'] else 'kept'}")
          for h in state["history"][-10:]],
        ("best model", best), ("state", state_f)])
    phase("finished", state["gen"])


def _anchor(args: argparse.Namespace, best: Path, gen: int) -> tuple[float, float] | None:
    """Every --anchor-every generations, match best.pt against --init: the gate only compares
    neighbours and cannot resolve small per-generation changes, so drift shows up here.

    Returns (score, upper end of the 95 % Elo interval)."""
    if not args.anchor_every or not args.gate_games or gen % args.anchor_every:
        return None
    from .match import MatchSpec, elo_diff, run_match
    from .search import Budget

    b = Budget.fixed(args.gate_playouts)
    spec = MatchSpec(str(best), b, b_ckpt=str(args.init), b_budget=b, device=args.device,
                     concurrent=math.ceil(args.gate_games / args.workers))
    res = run_match(spec, args.gate_games, args.workers, seed=10**6 + gen, desc=f"anchor g{gen:04d}")
    elo, hw = elo_diff([r for r, _ in res.games])
    logger.info("anchor: best vs init %.1f %% (Elo %+.0f +/- %.0f)", 100 * res.score(), elo, hw)
    return res.score(), elo + hw


def _reset_weights(latest: Path, best: Path) -> None:
    """Put best.pt's weights into the training checkpoint after a rejected gate.

    Otherwise the next generation resumes from the rejected weights, so a regression stays
    in the training lineage while only self-play reverts. Step and optimizer state are kept
    (momentum is stale but small at RL learning rates; a fresh optimizer would re-warm).
    """
    import torch

    ck = torch.load(latest, map_location="cpu", weights_only=False)
    ck["model"] = torch.load(best, map_location="cpu", weights_only=False)["model"]
    tmp = latest.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(latest)
    logger.info("gate rejected: training resumes from best.pt's weights")


def _mix_at(args: argparse.Namespace, gen: int) -> float:
    """P(self-play batch) for a generation: rises linearly from --mix to --mix-final."""
    frac = min(1.0, gen / args.mix_gens) if args.mix_gens > 0 else 1.0
    return float(args.mix + (args.mix_final - args.mix) * frac)


def _calibrate_resign(state: dict[str, Any], stats: dict[str, float], resign_q: float) -> None:
    """Tighten the resign threshold while more than 5 % of would-be resignations were wrong.

    Only resign-disabled games count. Below 20 of them the rate is too noisy to act on.
    ponytail: only ever tightens; loosen it too if resignations become too rare to save time.
    """
    would, false = stats.get("would_resign", 0), stats.get("false_resign", 0)
    if would >= 20 and false / would > 0.05:
        state["resign_q"] = max(-1.0, resign_q - 0.02)  # -1 disables resignation (q >= -1)
        logger.info("resign: %g/%g false -> threshold %.2f", false, would, state["resign_q"])


def _ckpt_step(path: Path) -> int:
    """Optimizer step stored in a training checkpoint, 0 if there is none."""
    if not path.exists():
        return 0
    import torch

    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("step", 0))


def _start_watch(args: argparse.Namespace, work: Path) -> Path | None:
    """Start the live board viewer in a background thread if --watch was given."""
    if args.watch is None:
        return None
    from .web import serve_watch

    live = work / "live"
    live.mkdir(parents=True, exist_ok=True)
    serve_watch(live, args.watch_host, args.watch)
    return live


def _model_flags(ckpt: Path) -> list[str]:
    """Model CLI flags reproducing a checkpoint's architecture (for --init)."""
    import torch

    c = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    flags = ["--d", str(c["d"]), "--layers", str(c["layers"]), "--heads", str(c["heads"]),
             "--ffn", c["ffn"], "--ffn-mult", str(c["ffn_mult"]), "--residual", c["residual"],
             "--attnres-block", str(c["attnres_block"]), "--plan-codes", str(c["plan_codes"]),
             "--plan-dim", str(c["plan_dim"]), "--plan-plies", str(c["plan_plies"])]
    if not c["smolgen"]:
        flags.append("--no-smolgen")
    return flags


def _sp_config(args: argparse.Namespace) -> SelfPlayConfig:
    openings: list[str] = []
    if args.openings:
        openings = [ln.strip() for ln in Path(args.openings).read_text().splitlines() if ln.strip()]
    return SelfPlayConfig(concurrent=args.concurrent, playouts_full=args.playouts,
                          playouts_fast=args.playouts_fast, p_full=args.p_full,
                          max_plies=args.max_plies, openings=openings, pipeline=args.pipeline,
                          policy_temp=args.policy_temp)


def main() -> None:
    try:
        _main()
    except KeyboardInterrupt:
        logger.warning("interrupted")
        raise SystemExit(130) from None


def _main() -> None:
    ap = argparse.ArgumentParser(description="Self-play generation and RL loop.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    gen = sub.add_parser("generate", help="play self-play games with one checkpoint")
    gen.add_argument("ckpt")
    gen.add_argument("--out", default="rl/buffer")
    gen.add_argument("--games", type=int, default=256)
    gen.add_argument("--tag", default="manual")
    loop = sub.add_parser("loop", help="generate -> train -> gate, repeated")
    loop.add_argument("--init", default=f"{CKPT_DIR}/sup/latest.pt", help="starting checkpoint (e.g. supervised)")
    loop.add_argument("--work", default="rl")
    loop.add_argument("--generations", type=int, default=50)
    loop.add_argument("--games", type=int, default=1024, help="self-play games per generation")
    loop.add_argument("--reuse", type=float, default=2.0,
                      help="average times each new self-play position is trained on (sets steps per generation)")
    loop.add_argument("--window", type=int, default=300_000, help="newest self-play positions to sample")
    loop.add_argument("--batch", type=int, default=512)
    # Supervised training decays to ~0 from 1e-3. 2e-4 without warmup knocked the net out of
    # that minimum (-115 Elo at gen 0); 2e-5 barely moved it (13 generations, 0 promotions).
    # 5e-5 sits between the two, and the warmup protects the fresh optimizer of generation 0.
    loop.add_argument("--lr", type=float, default=5e-5)
    loop.add_argument("--warmup", type=int, default=200, help="warmup steps at the start of the RL run")
    # 100k nodes: about 85 ms a position on one core, so a 31k-position generation labels in
    # about 3 min on 16 threads against about 67 min of self-play.
    loop.add_argument("--sf-nodes", type=int, default=100_000,
                      help="Stockfish nodes per value label, 0 = learn values from game results")
    loop.add_argument("--sf-threads", type=int, default=max(1, (os.cpu_count() or 2) - 4),
                      help="single-threaded Stockfish processes labelling in parallel")
    loop.add_argument("--stockfish", default="tools/stockfish/stockfish-linux-x86-64-universal")
    # Value target = q_ratio * search value + (1 - q_ratio) * label (Stockfish, or the game result
    # with --sf-nodes 0, where Leela's 0.2 cuts the noise of results). Stockfish already sees
    # further than a 400-playout search, so mixing in search values only adds the net's own bias.
    loop.add_argument("--q-ratio", type=float, default=0.0)
    loop.add_argument("--train-workers", type=int, default=4)
    loop.add_argument("--data", default="data/evals",
                      help="also mix in supervised shards (keeps the net anchored), '' for none")
    loop.add_argument("--mix", type=float, default=0.5, help="P(self-play batch) when --data is set, generation 0")
    loop.add_argument("--mix-final", type=float, default=0.8, help="P(self-play batch) from --mix-gens on")
    loop.add_argument("--mix-gens", type=int, default=10, help="generations over which --mix rises to --mix-final")
    loop.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                      help="torch.compile the training phase (2.9x faster steps, about a minute to compile)")
    loop.add_argument("--gate-games", type=int, default=100, help="0 skips the gate (always promote)")
    loop.add_argument("--gate-playouts", type=int, default=200)
    loop.add_argument("--anchor-every", type=int, default=5,
                      help="match best.pt against --init every N generations (0 = never)")
    for p in (gen, loop):
        log.add_args(p)
        # 8 overlaps the CPU tree search of some workers with GPU batches of others:
        # 5.35k playouts/s vs 4.7k at 4 (RTX 5070, ~5.2k evals/s raw), 4.7 GB VRAM
        p.add_argument("--workers", type=int, default=8, help="processes (each holds a GPU copy)")
        p.add_argument("--concurrent", type=int, default=64)
        p.add_argument("--playouts", type=int, default=400)
        p.add_argument("--playouts-fast", type=int, default=100)
        p.add_argument("--p-full", type=float, default=0.25)
        p.add_argument("--max-plies", type=int, default=400)
        p.add_argument("--policy-temp", type=float, default=1.0,
                       help="search policy temperature (use castle-match sweep's recommendation)")
        p.add_argument("--openings", help="file with one FEN or UCI move line per row")
        p.add_argument("--device", default="cuda", help="cuda or cpu")
        p.add_argument("--pipeline", action="store_true",
                       help="search games in two halves so the device and the CPU overlap (use with --workers 1)")
        p.add_argument("--watch", type=int, nargs="?", const=8001, metavar="PORT",
                       help="serve a live view of the self-play boards (default port 8001)")
        p.add_argument("--watch-host", default="127.0.0.1")
    args = ap.parse_args()
    log.setup(args.log_file)
    if args.cmd == "generate":
        live = _start_watch(args, Path(args.out).parent)
        if live:
            _write_json(live / "status.json", {"phase": "self-play", "gen": None, "since": time.time()})
        stats = generate_parallel(args.ckpt, args.out, args.games, args.workers, _sp_config(args),
                                  args.tag, args.device, live)
        if live:
            _write_json(live / "status.json", {"phase": "finished", "gen": None, "since": time.time()})
        log.summary("self-play complete", [(k, f"{v:g}") for k, v in stats.items()] + [("output", args.out)])
    else:
        rl_loop(args)


if __name__ == "__main__":
    main()
