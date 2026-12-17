"""Batched PUCT Monte Carlo tree search.

The tree, move generation and feature encoding live in the Rust core
(`castle._core`, rust/src/). This module drives it: each step gathers up to
`leaves_per_step` leaves from every tree into one batch, the network evaluates
the batch on the GPU, and the results are applied back to the trees.

How long each tree searches is set by a `Budget`: a fixed playout count, a
fixed time, or an adaptive range (floor, base, cap) in which the search stops
early once the result is settled and extends while it is not.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import chess
import numpy as np
import torch

from . import _core
from .encode import MAX_LEGAL
from .model import ChessNet


@dataclass
class SearchConfig:
    cpuct_init: float = 1.745
    cpuct_base: float = 38739.0
    cpuct_factor: float = 3.894
    fpu_reduction: float = 0.33
    policy_temp: float = 1.0  # softmax temperature on the policy logits
    virtual_loss: float = 1.0
    leaves_per_step: int = 1
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.0  # > 0 enables root noise (self-play)
    mlh_slope: float = 0.0  # moves-left utility; enable once the ML head is trained (RL)
    mlh_cap: float = 0.1
    mlh_threshold: float = 0.6
    plan_k: int = 0  # mix the top move of the k most likely plan codes into root priors
    plan_eps: float = 0.25


# Options the Rust tree reads; root noise and plan mixing are applied from Python.
_TREE_KEYS = ("cpuct_init", "cpuct_base", "cpuct_factor", "fpu_reduction", "policy_temp", "virtual_loss",
              "leaves_per_step", "mlh_slope", "mlh_cap", "mlh_threshold")


def _tree_config(cfg: SearchConfig) -> dict[str, float | int]:
    d = asdict(cfg)
    return {k: d[k] for k in _TREE_KEYS}


# ------------------------------------------------------------------ budget

# Leela Chess Zero (src/search/classic/stoppers): smart pruning factor 1.33 is its
# UCI default; KLD gain is checked every 100 nodes, and 5e-5 is the threshold its
# test80 self-play run used (Leela tunes it per net to reach a target average).
SMART_PRUNING = 1.33
KLD_INTERVAL = 100
KLD_MIN_GAIN = 5e-5
# Adaptive playout range: never stop a move before the floor, never pass the cap.
MIN_PLAYOUTS = 150
MAX_PLAYOUTS = 3000
# Starting values for the extension rule, to be confirmed by arena matches:
EXTEND_STEP = 0.5  # each extension adds half the base budget
BEST_CHANGE_WINDOW = 1 / 3  # best move changed within the last third of the playouts so far
Q_DROP = 0.1  # root value fell by this much since the previous search (5 % of expected score)
MIN_Q_VISITS = 0.1  # a move's Q counts against the best move from this share of its visits
UNBOUNDED = 10**9
# Positions whose network outputs interactive play keeps between moves (LRU), about 100 MB.
CACHE_SIZE = 200_000


@dataclass(frozen=True)
class Budget:
    """Search effort for one move; playouts count new visits at the root.

    `playouts` and `seconds` are soft limits. With `min_playouts` below and
    `max_playouts` / `max_seconds` above them the search adapts: from the floor
    on it may stop early (smart pruning, KLD gain), and at the soft limit it
    extends while the result is unstable (AlphaGo's rule: most-visited and
    highest-value moves disagree; Stockfish-style: the best move just changed
    or the evaluation fell).
    """

    playouts: int
    min_playouts: int | None = None
    max_playouts: int | None = None
    seconds: float | None = None
    max_seconds: float | None = None
    smart_pruning: float = 0.0
    kld_min_gain: float = 0.0
    adaptive: bool = False

    @classmethod
    def fixed(cls, playouts: int) -> Budget:
        return cls(playouts)

    @classmethod
    def timed(cls, seconds: float) -> Budget:
        """Exactly `seconds` (UCI movetime), no early stop or extension."""
        return cls(UNBOUNDED, 0, UNBOUNDED, seconds, seconds)

    @classmethod
    def adaptive_playouts(cls, playouts: int, min_playouts: int = MIN_PLAYOUTS,
                          max_playouts: int = MAX_PLAYOUTS) -> Budget:
        return cls(playouts, min(min_playouts, playouts), max(max_playouts, playouts),
                   smart_pruning=SMART_PRUNING, kld_min_gain=KLD_MIN_GAIN, adaptive=True)

    @classmethod
    def adaptive_time(cls, seconds: float, max_seconds: float, min_playouts: int = MIN_PLAYOUTS) -> Budget:
        """Clock play: `seconds` is the planned share, `max_seconds` the hard limit."""
        return cls(UNBOUNDED, min_playouts, UNBOUNDED, seconds, max(seconds, max_seconds),
                   smart_pruning=SMART_PRUNING, kld_min_gain=KLD_MIN_GAIN, adaptive=True)

    @classmethod
    def pruned(cls, playouts: int) -> Budget:
        """Fixed budget that stops once no other move can overtake the best one.

        With factor 1 the chosen move (most visits) is the one the full budget
        would choose, so this only saves time; it never changes a greedy move.
        """
        return cls(playouts, 1, playouts, smart_pruning=1.0)


def _lead(N: np.ndarray) -> float:
    top = np.partition(N, -2)[-2:]
    return float(top[1] - top[0])


class _Control:
    """Stop / extend decisions for one tree during one `run`."""

    def __init__(self, tree: MCTS, b: Budget, now: float) -> None:
        self.t, self.b = tree, b
        self.start_n, self.t0 = tree.n, now
        self.floor = b.playouts if b.min_playouts is None else b.min_playouts
        self.cap = b.playouts if b.max_playouts is None else b.max_playouts
        self.limit = b.playouts
        self.time_limit = b.seconds
        self.best, self.best_since = -1, 0
        self.kld_prev: np.ndarray | None = None
        self.kld_prev_n = 0.0
        self.finished = False

    def new(self) -> int:
        return self.t.n - self.start_n

    def done(self, now: float) -> bool:
        if not self.finished:
            self.finished = self._done(now)
        return self.finished

    def _done(self, now: float) -> bool:
        t, b = self.t, self.b
        new, elapsed = self.new(), now - self.t0
        if t.terminal is not None or new >= self.cap:
            return True
        if b.max_seconds is not None and elapsed >= b.max_seconds:
            return True
        if not t.expanded:
            return False
        N, W = t.tree.edges()
        if len(N) == 1:
            return True  # forced move
        self._track_best(N, W, new)
        if new < self.floor:
            return False
        remaining = self._remaining(new, elapsed)
        stable = not (b.adaptive and self._unstable(N, W, new))
        if stable and b.smart_pruning > 0 and _lead(N) > remaining / b.smart_pruning:
            return True
        if stable and b.kld_min_gain > 0 and self._kld_converged(N):
            return True
        if remaining > 0:
            return False
        return not (b.adaptive and not stable and self._extend())

    def _remaining(self, new: int, elapsed: float) -> float:
        """Playouts left before the soft limit; in time mode estimated from this search's speed."""
        rem = float(self.limit - new)
        if self.time_limit is not None:
            if elapsed >= self.time_limit:
                return 0.0
            if new > 0:  # no speed estimate before the first new playout (e.g. a reused, expanded root)
                rem = min(rem, (self.time_limit - elapsed) * new / max(elapsed, 1e-6))
        return rem

    def _track_best(self, N: np.ndarray, W: np.ndarray, new: int) -> None:
        best = _most_visited(N, W)
        if best != self.best:
            self.best, self.best_since = best, new

    def _unstable(self, N: np.ndarray, W: np.ndarray, new: int) -> bool:
        best = self.best
        q = np.where(N > 0, W / np.maximum(N, 1), -np.inf)
        contenders = N >= MIN_Q_VISITS * N[best]
        if q[contenders].max() > q[best]:
            return True
        if new - self.best_since < BEST_CHANGE_WINDOW * new:
            return True
        prev = self.t.previous_q()
        return prev is not None and self.t.root_q() < prev - Q_DROP

    def _kld_converged(self, N: np.ndarray) -> bool:
        """Leela's KldGainStopper: KL(previous || current visit distribution) per new node."""
        total = float(N.sum())
        if total < self.kld_prev_n + KLD_INTERVAL:
            return False
        converged = False
        if self.kld_prev is not None:
            seen = self.kld_prev > 0
            o = self.kld_prev[seen] / self.kld_prev_n
            n = N[seen] / total
            gain = float((o * np.log(o / n)).sum())
            converged = gain / (total - self.kld_prev_n) < self.b.kld_min_gain
        self.kld_prev, self.kld_prev_n = N.copy(), total
        return converged

    def _extend(self) -> bool:
        b = self.b
        if self.time_limit is not None:
            assert b.seconds is not None and b.max_seconds is not None
            if self.time_limit >= b.max_seconds:
                return False
            self.time_limit = min(b.max_seconds, self.time_limit + EXTEND_STEP * b.seconds)
            return True
        if self.limit >= self.cap:
            return False
        self.limit = min(self.cap, self.limit + max(1, int(EXTEND_STEP * b.playouts)))
        return True


# --------------------------------------------------------------- evaluator

Batch = tuple[np.ndarray, np.ndarray, np.ndarray]  # legal logits (B, L), wdl (B, 3), moves-left plies (B,)
EvalFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Batch]
Pending = Callable[[], Batch]  # waits for a submitted batch


def _pad(a: np.ndarray, rows: int, width: int | None = None, fill: int = 0) -> np.ndarray:
    out = np.full((rows, width or a.shape[1], *a.shape[2:]), fill, a.dtype)
    out[: len(a), : a.shape[1]] = a
    return out


def _unpack(packed: np.ndarray, L: int) -> Batch:
    W = packed.shape[1] - 4  # legal width on the device, L or MAX_LEGAL when padded
    return packed[:, :L], packed[:, W:W + 3], np.ascontiguousarray(packed[:, W + 3])


class Evaluator:
    """Batched network evaluation for search, with an optional position cache.

    Legal-move logits are picked out on the device, so only (B, L) values cross
    to the CPU instead of the full (B, 4168) policy. `submit` queues a batch and
    returns a function that waits for it, so the CPU can gather the next batch
    while the device works (see `run(pipeline=True)`).
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __init__(self, model: ChessNet, device: str | torch.device = "cuda", bf16: bool = True,
                 compile: bool | None = None, cache_size: int = 0) -> None:
        """Moves `model` to `device` and, on CUDA with bf16, converts it in place.

        compile: torch.compile with CUDA graphs. Defaults to $CASTLE_COMPILE=1.
        The first call per bucket is slow (compilation).
        cache_size: positions whose outputs are kept (LRU), 0 for none.
        """
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if bf16 and self.device.type == "cuda" else torch.float32
        self.model = model.to(self.device, self.dtype).eval()
        self.has_plan = model.plan is not None
        if compile is None:
            compile = os.environ.get("CASTLE_COMPILE", "0") == "1"
        self.compiled = bool(compile) and self.device.type == "cuda"
        self._infer = (torch.compile(self.model.infer, mode="reduce-overhead", dynamic=False)
                       if self.compiled else self.model.infer)
        # Few fixed shapes: CUDA graphs capture one graph per shape. Batches are
        # padded to BUCKETS and the legal width to MAX_LEGAL; padding rows are
        # dropped on the host.
        self.static = self.compiled
        self.cache_size = cache_size
        self.cache: OrderedDict[int, tuple[np.ndarray, np.ndarray, float]] = OrderedDict()

    def _upload(self, a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).to(self.device, non_blocking=True)

    @torch.inference_mode()
    def _launch(self, sq: np.ndarray, glob: np.ndarray, legal: np.ndarray) -> torch.Tensor:
        """Queue the network; rows [legal logits | wdl | ml] stay on the device until read."""
        out = self._infer(self._upload(sq), self._upload(glob))
        idx = self._upload(legal).long().clamp(min=0)  # -1 padding reads column 0
        return torch.cat([out["policy"].float().gather(1, idx), out["wdl"].float().softmax(-1),
                          (out["ml"].float() * 100).clamp(min=0)[:, None]], 1)

    def _submit(self, sq: np.ndarray, glob: np.ndarray, legal: np.ndarray) -> Pending:
        n, L = legal.shape
        if not self.static:
            packed = self._launch(sq, glob, legal)
            return lambda: _unpack(packed.cpu().numpy(), L)
        parts = []
        top = self.BUCKETS[-1]
        for s in range(0, n, top):
            m = min(top, n - s)
            size = next(b for b in self.BUCKETS if b >= m)
            parts.append((m, self._launch(_pad(sq[s:s + m], size), _pad(glob[s:s + m], size),
                                          _pad(legal[s:s + m], size, MAX_LEGAL, -1))))
        return lambda: _unpack(np.concatenate([p.cpu().numpy()[:m] for m, p in parts]), L)

    def submit(self, sq: np.ndarray, glob: np.ndarray, legal: np.ndarray, keys: np.ndarray) -> Pending:
        if not self.cache_size:
            return self._submit(sq, glob, legal)
        B, L = legal.shape
        logits = np.zeros((B, L), np.float32)
        wdl = np.zeros((B, 3), np.float32)
        ml = np.zeros(B, np.float32)
        miss = []
        for i, k in enumerate(keys.tolist()):
            hit = self.cache.get(k)
            if hit is None:
                miss.append(i)
                continue
            self.cache.move_to_end(k)
            logits[i, :len(hit[0])], wdl[i], ml[i] = hit
        if not miss:
            return lambda: (logits, wdl, ml)
        rows = np.array(miss)
        pending = self._submit(sq[rows], glob[rows], legal[rows])

        def collect() -> Batch:
            lg, w, m = pending()
            n_legal = (legal[rows] >= 0).sum(1)
            for j, i in enumerate(miss):
                logits[i], wdl[i], ml[i] = lg[j], w[j], m[j]
                self.cache[int(keys[i])] = (lg[j, :n_legal[j]].copy(), w[j].copy(), float(m[j]))
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return logits, wdl, ml

        return collect

    def __call__(self, sq: np.ndarray, glob: np.ndarray, legal: np.ndarray, keys: np.ndarray) -> Batch:
        return self.submit(sq, glob, legal, keys)()

    @torch.inference_mode()
    def plan_moves(self, sq: np.ndarray, glob: np.ndarray, idx: np.ndarray, k: int) -> list[int]:
        """Index (into the legal moves) of the best move under each of the top-k plan codes."""
        assert self.model.plan is not None
        out = self._infer(self._upload(sq[None]), self._upload(glob[None]))
        codes = out["plan_prior"][0].float().topk(k).indices
        s = out["squares"].expand(len(codes), -1, -1)
        logits = self.model.plan.code_policy(s, codes).float()
        legal = torch.as_tensor(idx, device=logits.device)
        return logits[:, legal].argmax(-1).tolist()


# --------------------------------------------------------------------- tree


def _most_visited(N: np.ndarray, W: np.ndarray) -> int:
    q = np.where(N > 0, W / np.maximum(N, 1), -2.0)
    return int(np.lexsort((q, N))[-1])  # most visits, ties by Q


class MCTS:
    """A Rust search tree plus the python-chess board at its root."""

    def __init__(self, board: chess.Board, cfg: SearchConfig, evaluator: Evaluator | None = None) -> None:
        self.board = board.copy()
        self.evaluator = evaluator
        self._cfg = cfg
        self.tree = _core.Tree(board.root().fen(), [m.uci() for m in board.move_stack], **_tree_config(cfg))
        self._last: tuple[chess.Color, float] | None = None  # (side to move, root Q) after the last search

    @property
    def cfg(self) -> SearchConfig:
        return self._cfg

    @cfg.setter
    def cfg(self, cfg: SearchConfig) -> None:
        self._cfg = cfg
        self.tree.set_config(**_tree_config(cfg))

    @property
    def n(self) -> int:
        return self.tree.n

    @property
    def terminal(self) -> float | None:
        return self.tree.terminal

    @property
    def expanded(self) -> bool:
        return self.tree.expanded

    def moves(self) -> list[chess.Move]:
        return [chess.Move.from_uci(u) for u in self.tree.moves()]

    def visits(self) -> np.ndarray:
        return self.tree.edges()[0]

    def prepare_root(self) -> None:
        """Root-only prior changes, once per root: plan diversity and Dirichlet noise."""
        t, cfg = self.tree, self._cfg
        if t.root_prepared or not t.expanded:
            return
        t.root_prepared = True
        k = len(t.moves())
        if cfg.plan_k and self.evaluator is not None and self.evaluator.has_plan and k > 1:
            sq, glob, idx = t.root_features()
            mix = np.zeros(k)
            for i in self.evaluator.plan_moves(sq, glob, idx, min(cfg.plan_k, k)):
                mix[i] += 1
            t.mix_root_prior(mix / mix.sum(), cfg.plan_eps)
        if cfg.dirichlet_eps > 0 and k > 1:
            t.mix_root_prior(np.random.dirichlet([cfg.dirichlet_alpha] * k), cfg.dirichlet_eps)

    def best_index(self, temperature: float = 0.0) -> int:
        N, W = self.tree.edges()
        if temperature <= 0:
            return _most_visited(N, W)
        top = N.max()
        if top <= 0:  # no visits (zero-sim search): fall back to uniform
            return int(np.random.randint(len(N)))
        p = (N / top) ** (1 / temperature)  # scaled so small temperatures cannot overflow
        return int(np.random.choice(len(N), p=p / p.sum()))

    def best_move(self, temperature: float = 0.0) -> chess.Move:
        return chess.Move.from_uci(self.tree.moves()[self.best_index(temperature)])

    def root_wdl(self) -> np.ndarray:
        return self.tree.root_wdl()

    def root_q(self) -> float:
        wdl = self.tree.root_wdl()
        return float(wdl[0] - wdl[2])

    def previous_q(self) -> float | None:
        """Root value after the previous search, from the current side to move."""
        if self._last is None:
            return None
        turn, q = self._last
        return q if turn == self.board.turn else -q

    def finish_search(self) -> None:
        self._last = (self.board.turn, self.root_q())

    def principal_variation(self, max_len: int = 20) -> list[chess.Move]:
        return [chess.Move.from_uci(u) for u in self.tree.principal_variation(max_len)]

    def advance(self, move: chess.Move) -> None:
        """Play `move`, keeping its subtree if it was searched."""
        self.tree.advance(move.uci())
        self.board.push(move)


def _submit(evaluator: EvalFn, sq: np.ndarray, glob: np.ndarray, legal: np.ndarray, keys: np.ndarray) -> Pending:
    if isinstance(evaluator, Evaluator):
        return evaluator.submit(sq, glob, legal, keys)
    out = evaluator(sq, glob, legal, keys)
    return lambda: out


def run(trees: Sequence[MCTS], evaluator: EvalFn, budgets: Budget | Sequence[Budget],
        stop: Callable[[], bool] | None = None, pipeline: bool = False) -> list[int]:
    """Search all trees until each budget is spent, or `stop()`. Returns new root visits per tree.

    pipeline: search the trees in two alternating halves, so one half's batch is on
    the device while the CPU expands the other half and gathers its next leaves.
    For a single worker process, where nothing else overlaps the two.
    """
    per_tree = [budgets] * len(trees) if isinstance(budgets, Budget) else list(budgets)
    now = time.monotonic()
    controls = [_Control(t, b, now) for t, b in zip(trees, per_tree)]
    for t in trees:
        t.prepare_root()
    groups = [controls[0::2], controls[1::2]] if pipeline and len(controls) > 1 else [controls]
    inflight: list[tuple[list[Any], Pending] | None] = [None] * len(groups)
    stopped = False
    while True:
        busy = False
        for i, group in enumerate(groups):
            job = inflight[i]
            if job is not None:
                inflight[i] = None
                _core.apply(job[0], *job[1]())
                for c in group:
                    c.t.prepare_root()
            now = time.monotonic()
            active = [] if stopped else [c for c in group if not c.done(now)]
            if not active:
                continue
            busy = True
            handles = [c.t.tree for c in active]
            sq, glob, legal, keys = _core.gather(handles)
            if len(sq):
                inflight[i] = (handles, _submit(evaluator, sq, glob, legal, keys))
        if not busy:
            break  # nothing was submitted this round, so nothing is in flight
        if stop is not None and stop():
            stopped = True  # one more round applies the batches in flight
    for t in trees:
        t.finish_search()
    return [c.new() for c in controls]
