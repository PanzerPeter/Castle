"""Batched PUCT Monte Carlo tree search.

Many trees (games) are searched together: each step gathers up to
`leaves_per_step` leaves per tree (virtual loss keeps them apart), encodes
them on the CPU, and evaluates them all in one GPU forward pass.

Values are stored from the perspective of the side to move at each node:
node.w / node.n is that node's own Q; edge arrays W[a] / N[a] are from the
parent's perspective.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Sequence

import chess
import numpy as np
import torch

from .encode import Encoded, encode
from .model import ChessNet

# ponytail: pure-Python tree, a few thousand nodes/s per process; move the tree
# to Rust (PyO3) when self-play throughput becomes the bottleneck.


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


class Node:
    __slots__ = ("moves", "idx", "P", "N", "W", "D", "children", "n", "w", "d", "ml",
                 "terminal", "pending")

    def __init__(self) -> None:
        self.moves: list[chess.Move] = []
        self.idx: np.ndarray | None = None
        self.P: np.ndarray | None = None  # None until expanded
        self.N = self.W = self.D = np.zeros(0)
        self.children: list[Node | None] = []
        self.n = 0
        self.w = 0.0
        self.d = 0.0
        self.ml = 0.0
        self.terminal: float | None = None  # value for the side to move if game over
        self.pending = False


@dataclass
class Pending:
    path: list[tuple[Node, int]]
    node: Node
    enc: Encoded


EvalResult = tuple[np.ndarray, np.ndarray, float]  # legal logits, wdl, moves-left (plies)


class Evaluator:
    """Batched network evaluation for search."""

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __init__(self, model: ChessNet, device: str | torch.device = "cuda", bf16: bool = True,
                 compile: bool | None = None) -> None:
        """Moves `model` to `device` and, on CUDA with bf16, converts it in place.

        compile: torch.compile with CUDA graphs; batches are padded to BUCKETS so
        only a few static shapes get captured. Defaults to $CASTLE_COMPILE=1.
        The first call per bucket is slow (compilation).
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

    @torch.inference_mode()
    def _forward(self, encs: Sequence[Encoded]) -> dict[str, torch.Tensor]:
        sq_np = np.stack([e.sq for e in encs])
        glob_np = np.stack([e.glob for e in encs])
        n = len(encs)
        if not self.compiled:
            sq = torch.from_numpy(sq_np).to(self.device, non_blocking=True)
            glob = torch.from_numpy(glob_np).to(self.device, non_blocking=True)
            return self.model.infer(sq, glob)
        parts: list[dict[str, torch.Tensor]] = []
        top = self.BUCKETS[-1]
        for start in range(0, n, top):
            m = min(top, n - start)
            size = next(b for b in self.BUCKETS if b >= m)
            sq_pad = np.zeros((size, *sq_np.shape[1:]), np.uint8)
            glob_pad = np.zeros((size, *glob_np.shape[1:]), np.uint8)
            sq_pad[:m], glob_pad[:m] = sq_np[start:start + m], glob_np[start:start + m]
            out = self._infer(torch.from_numpy(sq_pad).to(self.device), torch.from_numpy(glob_pad).to(self.device))
            parts.append({k: v[:m].clone() for k, v in out.items()})
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def __call__(self, encs: Sequence[Encoded]) -> list[EvalResult]:
        out = self._forward(encs)
        packed = torch.cat([out["policy"].float(), out["wdl"].float().softmax(-1),
                            (out["ml"].float() * 100).clamp(min=0)[:, None]], 1).cpu().numpy()
        P = out["policy"].shape[1]
        return [(packed[i, e.idx], packed[i, P:P + 3], float(packed[i, P + 3]))
                for i, e in enumerate(encs)]

    @torch.inference_mode()
    def plan_moves(self, enc: Encoded, k: int) -> list[int]:
        """Index (into enc.moves) of the best move under each of the top-k plan codes."""
        assert self.model.plan is not None
        out = self._forward([enc])
        codes = out["plan_prior"][0].float().topk(k).indices
        s = out["squares"].expand(len(codes), -1, -1)
        logits = self.model.plan.code_policy(s, codes).float()
        legal = torch.as_tensor(enc.idx, device=logits.device)
        return logits[:, legal].argmax(-1).tolist()


def _softmax(x: np.ndarray, temp: float) -> np.ndarray:
    z = (x - x.max()) / temp
    e = np.exp(z)
    out: np.ndarray = e / e.sum()
    return out


class MCTS:
    def __init__(self, board: chess.Board, cfg: SearchConfig, evaluator: Evaluator | None = None) -> None:
        self.board = board.copy()
        self.cfg = cfg
        self.evaluator = evaluator
        self.root = Node()
        self._root_prepared = False

    # ------------------------------------------------------------ selection

    def _select(self, node: Node) -> int:
        cfg = self.cfg
        assert node.P is not None
        N = node.N
        n_tot = N.sum()
        c = cfg.cpuct_init + cfg.cpuct_factor * math.log((n_tot + cfg.cpuct_base) / cfg.cpuct_base)
        visited = N > 0
        q_parent = node.w / node.n if node.n else 0.0
        fpu = q_parent - cfg.fpu_reduction * math.sqrt(float(node.P[visited].sum()))
        Q = np.where(visited, node.W / np.maximum(N, 1), fpu)
        score = Q + c * node.P * math.sqrt(max(n_tot, 1.0)) / (1 + N)
        if cfg.mlh_slope and abs(q_parent) > cfg.mlh_threshold:
            m = np.array([ch.ml if ch is not None and ch.P is not None else node.ml - 1
                          for ch in node.children])
            effect = np.clip(cfg.mlh_slope * (m - node.ml), -cfg.mlh_cap, cfg.mlh_cap)
            scale = (abs(q_parent) - cfg.mlh_threshold) / (1 - cfg.mlh_threshold)
            score = score - math.copysign(1.0, q_parent) * effect * scale
        return int(np.argmax(score))

    def _rule_terminal(self, board: chess.Board) -> float | None:
        """Draw by rule inside the tree (twofold repetition counts as a draw)."""
        if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
            return 0.0
        return None

    def gather(self, max_leaves: int) -> list[Pending]:
        out: list[Pending] = []
        vl = self.cfg.virtual_loss
        board = self.board
        for _ in range(max_leaves):
            node, path = self.root, []
            while node.terminal is None and node.P is not None:
                a = self._select(node)
                path.append((node, a))
                node.N[a] += vl
                node.W[a] -= vl
                board.push(node.moves[a])
                child = node.children[a]
                if child is None:
                    child = node.children[a] = Node()
                node = child
            try:
                if node.pending:  # collision with a leaf already waiting for the net
                    self._undo_vl(path)
                    break
                if node.terminal is None and node.P is None:
                    term = self._rule_terminal(board) if path else None
                    if term is None:
                        enc = encode(board)
                        if not enc.moves:
                            term = -1.0 if board.is_check() else 0.0
                        else:
                            node.pending = True
                            out.append(Pending(path, node, enc))
                            continue
                    node.terminal = term
                assert node.terminal is not None
                self._backup(path, node, node.terminal, 1.0 if node.terminal == 0 else 0.0)
            finally:
                for _ in path:
                    board.pop()
        return out

    # ------------------------------------------------------------ expansion

    def apply(self, p: Pending, result: EvalResult) -> None:
        logits, wdl, ml = result
        node = p.node
        k = len(p.enc.moves)
        node.moves, node.idx = p.enc.moves, p.enc.idx
        node.P = _softmax(logits.astype(np.float64), self.cfg.policy_temp)
        node.N, node.W, node.D = np.zeros(k), np.zeros(k), np.zeros(k)
        node.children = [None] * k
        node.ml = ml
        node.pending = False
        if node is self.root:
            self._prepare_root(p.enc)
        self._backup(p.path, node, float(wdl[0] - wdl[2]), float(wdl[1]))

    def _prepare_root(self, enc: Encoded | None = None) -> None:
        """Root-only prior modifications: Dirichlet noise and plan diversity."""
        root, cfg = self.root, self.cfg
        if self._root_prepared or root.P is None:
            return
        self._root_prepared = True
        k = len(root.moves)
        if cfg.plan_k and self.evaluator is not None and self.evaluator.has_plan and k > 1:
            enc = enc or encode(self.board)
            mix = np.zeros(k)
            for i in self.evaluator.plan_moves(enc, min(cfg.plan_k, k)):
                mix[i] += 1
            root.P = (1 - cfg.plan_eps) * root.P + cfg.plan_eps * mix / mix.sum()
        if cfg.dirichlet_eps > 0 and k > 1:
            noise = np.random.dirichlet([cfg.dirichlet_alpha] * k)
            root.P = (1 - cfg.dirichlet_eps) * root.P + cfg.dirichlet_eps * noise

    def _undo_vl(self, path: list[tuple[Node, int]]) -> None:
        vl = self.cfg.virtual_loss
        for n, a in path:
            n.N[a] -= vl
            n.W[a] += vl

    def _backup(self, path: list[tuple[Node, int]], leaf: Node, v: float, d: float) -> None:
        vl = self.cfg.virtual_loss
        leaf.n += 1
        leaf.w += v
        leaf.d += d
        for n, a in reversed(path):
            v = -v
            n.N[a] += 1 - vl
            n.W[a] += v + vl
            n.D[a] += d
            n.n += 1
            n.w += v
            n.d += d

    # ------------------------------------------------------------ results

    def visits(self) -> np.ndarray:
        return self.root.N.copy()

    @staticmethod
    def _most_visited(node: Node) -> int:
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1), -2.0)
        return int(np.lexsort((q, node.N))[-1])  # most visits, ties by Q

    def best_index(self, temperature: float = 0.0) -> int:
        N = self.root.N
        if temperature <= 0:
            return self._most_visited(self.root)
        p = N ** (1 / temperature)
        return int(np.random.choice(len(N), p=p / p.sum()))

    def best_move(self, temperature: float = 0.0) -> chess.Move:
        return self.root.moves[self.best_index(temperature)]

    def root_wdl(self) -> np.ndarray:
        r = self.root
        if r.n == 0:
            return np.array([0.0, 1.0, 0.0])
        q, d = r.w / r.n, r.d / r.n
        return np.clip(np.array([(1 + q - d) / 2, d, (1 - q - d) / 2]), 0, 1)

    def principal_variation(self, max_len: int = 20) -> list[chess.Move]:
        pv: list[chess.Move] = []
        node = self.root
        while node.P is not None and node.N.sum() > 0 and len(pv) < max_len:
            a = self._most_visited(node)
            pv.append(node.moves[a])
            child = node.children[a]
            if child is None:
                break
            node = child
        return pv

    def advance(self, move: chess.Move) -> None:
        """Play `move`, keeping its subtree if it was searched."""
        child = None
        if self.root.P is not None and move in self.root.moves:
            child = self.root.children[self.root.moves.index(move)]
        self.root = child if child is not None and child.P is not None else Node()
        self.board.push(move)
        self._root_prepared = False


def run(trees: Sequence[MCTS], evaluator: Callable[[Sequence[Encoded]], list[EvalResult]],
        playouts: int | Sequence[int], stop: Callable[[], bool] | None = None) -> None:
    """Search all trees until each has `playouts` new visits (per tree if a sequence), or `stop()`."""
    for t in trees:
        if t.root.P is not None:
            t._prepare_root()
    per_tree = [playouts] * len(trees) if isinstance(playouts, int) else list(playouts)
    targets = [t.root.n + p for t, p in zip(trees, per_tree)]
    while True:
        active = [t for t, n in zip(trees, targets) if t.root.n < n and t.root.terminal is None]
        if not active:
            return
        batch: list[tuple[MCTS, Pending]] = []
        for t in active:
            batch.extend((t, p) for p in t.gather(t.cfg.leaves_per_step))
        if batch:
            for (t, p), r in zip(batch, evaluator([p.enc for _, p in batch])):
                t.apply(p, r)
        if stop is not None and stop():
            return
