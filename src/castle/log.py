"""Shared terminal output: headers, summary tables, durations, noise filters."""
from __future__ import annotations

import logging
import multiprocessing as mp
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from tqdm import tqdm

WIDTH = 72

_progress: Any = None  # shared [items done, points] in pool workers, see pool_map


def _init_progress(arr: Any) -> None:
    global _progress
    _progress = arr


def tick(points: float = 0.0) -> None:
    """Count one finished item (game) towards the pool_map bar; no-op outside it."""
    if _progress is not None:
        with _progress.get_lock():
            _progress[0] += 1
            _progress[1] += points


def pool_map(fn: Callable[[Any], Any], jobs: list[Any], total: int, desc: str, unit: str = "game",
             score: bool = False) -> list[Any]:
    """`Pool.map` over spawned processes with one tqdm bar for all of them.

    Workers report progress with `tick()`. `score` shows the points ticked so far.
    """
    ctx = mp.get_context("spawn")
    arr = ctx.Array("d", 2)
    with (ctx.Pool(len(jobs), initializer=_init_progress, initargs=(arr,)) as pool,
          tqdm(total=total, desc=desc, unit=unit, dynamic_ncols=True, smoothing=0.1) as bar):
        res = pool.map_async(fn, jobs)
        while True:
            res.wait(0.5)
            n, pts = int(arr[0]), arr[1]
            if score and n:
                bar.set_postfix_str(f"score {pts:g}/{n} ({100 * pts / n:.1f} %)", refresh=False)
            bar.update(n - bar.n)
            if res.ready():
                return res.get()


def check_workers(device: str, workers: int) -> None:
    """A TPU chip is owned by one process: batch more games in it instead."""
    if device.startswith("tpu") and workers > 1:
        raise SystemExit(f"--device {device} serves one process: use --workers 1 and raise --concurrent")


def quiet() -> None:
    """Silence known harmless torch/inductor warnings."""
    # (?s): the inductor message starts with a newline, which "." skips by default
    warnings.filterwarnings("ignore", message="(?s).*Online softmax.*")
    warnings.filterwarnings("ignore", message="(?s).*Mismatch dtype between input and weight.*")
    # "Not enough SMs" is a logging record, not a warning
    logging.getLogger("torch._inductor.utils").addFilter(lambda r: "Not enough SMs" not in r.getMessage())


def dur(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s" if m else f"{s}s"


def header(title: str, rows: Sequence[tuple[str, object]] = ()) -> None:
    print("=" * WIDTH)
    print(f" {title}")
    print("=" * WIDTH)
    _rows(rows)


def summary(title: str, rows: Sequence[tuple[str, object]]) -> None:
    print("\n" + "-" * WIDTH)
    print(f" {title}")
    print("-" * WIDTH)
    _rows(rows)
    print("-" * WIDTH)


def _rows(rows: Sequence[tuple[str, object]]) -> None:
    w = max((len(k) for k, _ in rows), default=0)
    for k, v in rows:
        print(f"  {k:<{w}}  {v}")
