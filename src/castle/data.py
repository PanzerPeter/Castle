"""Training data.

Supervised: the Lichess evaluation dump (lichess_db_eval.jsonl.zst). `prep`
streams it into compact .npy record shards (FEN + multipv + principal
variation). Features and labels are built on the fly in DataLoader workers,
so changing the encoder never needs a re-prep.

Self-play: .npz chunks written by selfplay.py, already encoded.

Both streams yield the same batch dict (see BATCH_KEYS).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import chess
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from . import log
from .encode import POLICY_SIZE, encode, legal_padded, move_index

MAX_MPV = 8
MAX_PV = 12
MAX_PLAN = 8  # plies of future moves stored for the plan codebook
THREAT_PLIES = 4
MATE = 30000  # |score| >= MATE - 1000 encodes a mate; MATE - |score| = moves to mate
PAD_CP = -32768

REC_DTYPE = np.dtype(
    [("fen", "S90"), ("mpv", "S5", (MAX_MPV,)), ("cp", "<i2", (MAX_MPV,)), ("pv", "S5", (MAX_PV,))]
)

BATCH_KEYS = (
    "sq", "glob", "legal", "policy", "wdl", "q", "ml", "opp", "threat", "threat_valid", "pv",
)


@dataclass(frozen=True)
class LabelConfig:
    """Converting engine scores to targets.

    WDL uses a logistic model in centipawns, W = sigmoid((cp - a) / b),
    L = sigmoid((-cp - a) / b), D = 1 - W - L. a = 80, b = 50 gives about 66 %
    draws at 0.00 and about 50 % wins at +1.20; tune to taste (Stockfish's own
    model is steeper: it normalises cp so +1.00 = 50 % wins at move 32).
    """

    wdl_a: float = 80.0
    wdl_b: float = 50.0
    policy_temp: float = 0.05  # softmax temperature over multipv expected scores


# ------------------------------------------------------------- score helpers


def encode_score(cp: int | None, mate: int | None) -> int:
    """White-POV centipawns / mate-in-n to one int16."""
    if mate is not None:
        n = min(abs(int(mate)), 999)
        return (MATE - n) if mate > 0 else -(MATE - n)
    assert cp is not None
    return int(max(-20000, min(20000, cp)))


def is_mate(score: int) -> bool:
    return abs(score) >= MATE - 1000


def score_to_wdl(score: int, lc: LabelConfig) -> np.ndarray:
    """Side-to-move score -> (W, D, L)."""
    if is_mate(score):
        return np.array([1.0, 0.0, 0.0] if score > 0 else [0.0, 0.0, 1.0], np.float32)
    w = 1 / (1 + math.exp(-(score - lc.wdl_a) / lc.wdl_b))
    loss = 1 / (1 + math.exp(-(-score - lc.wdl_a) / lc.wdl_b))
    return np.array([w, 1 - w - loss, loss], np.float32)


def expected_score(score: int, lc: LabelConfig) -> float:
    if is_mate(score):
        n = MATE - abs(score)
        return 1 - 1e-3 * n if score > 0 else 1e-3 * n
    w, d, _ = score_to_wdl(score, lc)
    return float(w + 0.5 * d)


# ------------------------------------------------------------- prep


def _open_text(path: str) -> io.TextIOBase:
    if path == "-":
        return sys.stdin  # type: ignore[return-value]
    if path.endswith(".zst"):
        import zstandard

        raw = open(path, "rb")
        stream = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
        return io.TextIOWrapper(stream, encoding="utf-8")
    return open(path, encoding="utf-8")


def parse_eval_line(line: str, min_depth: int) -> np.void | None:
    """One JSON line of the Lichess eval dump -> one record, or None to skip."""
    obj = json.loads(line)
    evals = [e for e in obj.get("evals", ()) if e.get("pvs") and e.get("depth", 0) >= min_depth]
    if not evals:
        return None
    best = max(evals, key=lambda e: (e["depth"], len(e["pvs"])))
    rec = np.zeros((), REC_DTYPE)
    fen = obj["fen"].encode()
    if len(fen) > 90:
        return None
    rec["fen"] = fen
    rec["cp"][:] = PAD_CP
    for i, pv in enumerate(best["pvs"][:MAX_MPV]):
        line_moves = pv.get("line", "").split()
        if not line_moves:
            return None
        rec["mpv"][i] = line_moves[0].encode()
        rec["cp"][i] = encode_score(pv.get("cp"), pv.get("mate"))
        if i == 0:
            for j, u in enumerate(line_moves[:MAX_PV]):
                rec["pv"][j] = u.encode()
    return rec[()]  # type: ignore[return-value]  # a 0-d record indexes to np.void, like a shard row


def prep(src: str, out_dir: str, max_positions: int, shard_size: int, min_depth: int,
         sample: float = 1.0, seed: int = 0) -> None:
    """Stream the dump into shards. `sample` < 1 keeps each line with that
    probability, so a capped run still covers the whole file uniformly."""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    buf = np.zeros(shard_size, REC_DTYPE)
    n_buf = n_total = n_shards = n_skipped = 0
    t0 = time.time()

    def flush() -> None:
        nonlocal n_buf, n_shards
        if n_buf:
            np.save(out / f"shard_{n_shards:05d}.npy", buf[:n_buf])
            n_shards += 1
            n_buf = 0

    with _open_text(src) as f, log.Bar("prep", max_positions, "pos") as bar:
        for line in f:
            if sample < 1.0 and rng.random() >= sample:
                continue
            try:
                rec = parse_eval_line(line, min_depth)
            except (ValueError, KeyError, TypeError):
                rec = None
            if rec is None:
                n_skipped += 1
                continue
            buf[n_buf] = rec
            n_buf += 1
            n_total += 1
            if not n_total & 0xFFF:  # rich updates cost more than a parsed line, so batch them
                bar.set(n_total)
            if n_buf == shard_size:
                flush()
                bar.info(f"shards {n_shards}, skipped {n_skipped}")
            if n_total >= max_positions:
                break
        bar.set(n_total)
    flush()
    meta = {"positions": n_total, "shards": n_shards, "skipped": n_skipped, "min_depth": min_depth,
            "sample": sample, "source": src}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log.summary("prep complete", [*meta.items(), ("wall time", log.dur(time.time() - t0)),
                                  ("output", out)])


# ------------------------------------------------------------- labels


def _empty_sample() -> dict[str, Any]:
    return {
        "policy": np.zeros(POLICY_SIZE, np.float32),
        "wdl": np.zeros(3, np.float32),
        "q": np.zeros(3, np.float32),
        "ml": np.float32(-1),
        "opp": np.int64(-1),
        "threat": np.zeros(64, np.float32),
        "threat_valid": np.float32(0),
        "pv": np.full(MAX_PLAN, -1, np.int64),
    }


def future_labels(board: chess.Board, moves: list[chess.Move], sample: dict[str, Any]) -> None:
    """Fill opp / threat / pv labels from the moves that follow `board`.

    opp:    the opponent's reply (moves[1]) indexed in the opponent's own frame
    threat: squares (side-to-move frame) whose piece is captured within THREAT_PLIES
    pv:     the next MAX_PLAN moves, each indexed in its mover's frame
    """
    stm = board.turn
    flip = 56 if stm == chess.BLACK else 0
    b = board.copy(stack=False)
    origin = {s: s for s in chess.SquareSet(b.occupied)}
    for ply, m in enumerate(moves[:MAX_PLAN]):
        if ply < MAX_PLAN:
            sample["pv"][ply] = move_index(m, b.turn)
        if ply == 1:
            sample["opp"] = np.int64(move_index(m, b.turn))
        if ply < THREAT_PLIES:
            if b.is_capture(m):
                cap = m.to_square
                if b.is_en_passant(m):
                    cap = m.to_square + (-8 if b.turn == chess.WHITE else 8)
                o = origin.get(cap)
                if o is not None:
                    sample["threat"][o ^ flip] = 1.0
            if b.is_castling(m):
                rank = m.from_square & 56
                kingside = (m.to_square & 7) > (m.from_square & 7)
                r_from, r_to = (rank + 7, rank + 5) if kingside else (rank, rank + 3)
                rook_origin = origin.pop(r_from, None)
                if rook_origin is not None:
                    origin[r_to] = rook_origin
        o = origin.pop(m.from_square, None)
        if o is not None:
            origin[m.to_square] = o
        b.push(m)
    if moves:
        sample["threat_valid"] = np.float32(1)


def supervised_sample(rec: np.void, lc: LabelConfig) -> dict[str, Any]:
    """Record -> features + labels. Raises ValueError on malformed records."""
    fen = rec["fen"].decode()
    if len(fen.split()) == 4:
        fen += " 0 1"
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError(f"invalid position {fen}")
    stm = board.turn
    sign = 1 if stm == chess.WHITE else -1
    enc = encode(board)
    if not enc.moves:
        raise ValueError("no legal moves")
    sample = _empty_sample()

    scores, idxs = [], []
    for u, cp in zip(rec["mpv"], rec["cp"]):
        if not u or cp == PAD_CP:
            break
        m = board.parse_uci(u.decode())  # also accepts king-takes-rook castling
        idxs.append(move_index(m, stm))
        scores.append(sign * int(cp))
    if not idxs:
        raise ValueError("no multipv moves")
    es = np.array([expected_score(s, lc) for s in scores])
    w = np.exp((es - es.max()) / lc.policy_temp)
    np.add.at(sample["policy"], idxs, w / w.sum())

    best = scores[int(np.argmax(es))]
    sample["wdl"] = score_to_wdl(best, lc)
    sample["q"] = sample["wdl"].copy()
    if is_mate(best):
        n = MATE - abs(best)
        sample["ml"] = np.float32(2 * n - 1 if best > 0 else 2 * n)

    pv_moves: list[chess.Move] = []
    b = board.copy(stack=False)
    for u in rec["pv"]:
        if not u:
            break
        try:
            m = b.parse_uci(u.decode())
        except ValueError:
            break
        pv_moves.append(m)
        b.push(m)
    future_labels(board, pv_moves, sample)

    sample["sq"] = enc.sq
    sample["glob"] = enc.glob
    sample["legal"] = legal_padded(enc.idx)
    return sample


def collate(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.stack([s[k] for s in samples])) for k in BATCH_KEYS}


# ------------------------------------------------------------- datasets


def _seed() -> np.random.Generator:
    info = get_worker_info()
    wid = info.id if info is not None else 0
    return np.random.default_rng((int(time.time() * 1000) + 7919 * wid) % 2**32)


class SupervisedStream(IterableDataset):  # type: ignore[type-arg]
    """Infinite random batches from prepped shards (or one pass if `sequential`)."""

    def __init__(self, shards: list[Path], batch_size: int, lc: LabelConfig = LabelConfig(),
                 sequential: bool = False, limit: int | None = None) -> None:
        self.shards, self.batch_size, self.lc = shards, batch_size, lc
        self.sequential, self.limit = sequential, limit

    def _open(self) -> tuple[list[np.ndarray], np.ndarray]:
        arrays = [np.load(p, mmap_mode="r") for p in self.shards]
        offsets = np.cumsum([0] + [len(a) for a in arrays])
        return arrays, offsets

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        arrays, offsets = self._open()
        total = int(offsets[-1])
        rng = _seed()
        if self.sequential:
            n = min(total, self.limit or total)
            info = get_worker_info()
            wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
            starts = range(wid * self.batch_size, n, nw * self.batch_size)
            for start in starts:
                idx = np.arange(start, min(start + self.batch_size, n))
                batch = self._batch(arrays, offsets, idx, rng, resample=False)
                if batch is not None:
                    yield batch
            return
        while True:
            batch = self._batch(arrays, offsets, rng.integers(0, total, self.batch_size), rng, True)
            if batch is not None:
                yield batch

    def _batch(self, arrays: list[np.ndarray], offsets: np.ndarray, idx: np.ndarray,
               rng: np.random.Generator, resample: bool) -> dict[str, torch.Tensor] | None:
        samples = []
        total = int(offsets[-1])
        for i in idx:
            for _ in range(10):
                s = int(np.searchsorted(offsets, i, side="right") - 1)
                try:
                    samples.append(supervised_sample(arrays[s][i - offsets[s]], self.lc))
                    break
                except (ValueError, AssertionError):
                    if not resample:
                        break
                    i = rng.integers(0, total)
        return collate(samples) if samples else None


class SelfPlayStream(IterableDataset):  # type: ignore[type-arg]
    """Infinite random batches from the newest self-play chunks holding `window` positions.

    Counted in positions, not chunks: chunk size varies with game length and resignations.
    The value target mixes the game result with the root search value by `q_ratio`
    (Leela's q_ratio), which cuts the noise of results in a draw-heavy buffer.
    """

    def __init__(self, buffer_dir: Path, batch_size: int, window: int, q_ratio: float = 0.0,
                 reload_every: int = 200) -> None:
        self.dir, self.batch_size, self.window, self.reload_every = buffer_dir, batch_size, window, reload_every
        self.q_ratio = q_ratio

    def _load(self) -> dict[str, np.ndarray]:
        files = sorted(self.dir.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            raise FileNotFoundError(f"no self-play chunks in {self.dir}")
        parts: list[dict[str, np.ndarray]] = []
        n = 0
        for f in files:
            if n >= self.window:
                break
            parts.append(dict(np.load(f)))
            n += len(parts[-1]["ml"])
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        rng = _seed()
        data: dict[str, np.ndarray] = {}
        n_batches = 0
        while True:
            if n_batches % self.reload_every == 0:
                data = self._load()
            n_batches += 1
            idx = rng.integers(0, len(data["sq"]), self.batch_size)
            yield selfplay_batch(data, idx, self.q_ratio)


def selfplay_batch(data: dict[str, np.ndarray], idx: np.ndarray, q_ratio: float = 0.0) -> dict[str, torch.Tensor]:
    B = len(idx)
    policy = np.zeros((B, POLICY_SIZE), np.float32)
    pi, pp = data["pol_idx"][idx].astype(np.int64), data["pol_p"][idx].astype(np.float32)
    rows = np.repeat(np.arange(B), pi.shape[1])
    valid = pi.reshape(-1) >= 0
    np.add.at(policy, (rows[valid], pi.reshape(-1)[valid]), pp.reshape(-1)[valid])
    out = {
        "sq": data["sq"][idx], "glob": data["glob"][idx], "legal": data["legal"][idx],
        "policy": policy,
        "wdl": (1 - q_ratio) * data["wdl"][idx].astype(np.float32) + q_ratio * data["q"][idx].astype(np.float32),
        "q": data["q"][idx].astype(np.float32), "ml": data["ml"][idx].astype(np.float32),
        "opp": data["opp"][idx].astype(np.int64), "threat": data["threat"][idx].astype(np.float32),
        "threat_valid": data["threat_valid"][idx].astype(np.float32),
        "pv": data["pv"][idx].astype(np.int64),
    }
    return {k: torch.from_numpy(np.ascontiguousarray(out[k])) for k in BATCH_KEYS}


def list_shards(data_dir: str | Path) -> list[Path]:
    shards = sorted(Path(data_dir).glob("shard_*.npy"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npy in {data_dir} (run castle-prep first)")
    return shards


def main() -> None:
    ap = argparse.ArgumentParser(description="Prep the Lichess eval dump into record shards.")
    ap.add_argument("src", nargs="?", default="data/lichess_db_eval.jsonl.zst",
                    help="lichess_db_eval.jsonl.zst (or .jsonl, or - for stdin)")
    ap.add_argument("out", nargs="?", default="data/evals", help="output directory")
    ap.add_argument("--max-positions", type=int, default=200_000_000)
    ap.add_argument("--shard-size", type=int, default=1_000_000)
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--sample", type=float, default=0.5,
                    help="keep each line with this probability (0.5 keeps ~190M of the ~420M dump)")
    ap.add_argument("--seed", type=int, default=0)
    log.add_args(ap)
    args = ap.parse_args()
    log.setup(args.log_file)
    prep(args.src, args.out, args.max_positions, args.shard_size, args.min_depth, args.sample, args.seed)


if __name__ == "__main__":
    main()
