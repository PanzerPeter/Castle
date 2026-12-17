"""Shared terminal output: logging setup, progress bars, headers, summary tables, durations.

Every module logs through `get(__name__)`; entry points call `setup()` once. Logger
output, progress bars and tables share one rich console, so a log line never tears a
live bar. `--log-file` mirrors everything except the bars into a plain-text file.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import signal
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any, TextIO

from rich.console import Console, RenderableType
from rich.padding import Padding
from rich.progress import BarColumn, Progress, ProgressColumn, TaskProgressColumn, TextColumn, \
    TimeElapsedColumn, TimeRemainingColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

_ROOT = "castle"
_console = Console()
_file: TextIO | None = None

_progress: Any = None  # shared [items done, points] in pool workers, see pool_map


def get(name: str) -> logging.Logger:
    """Logger under the shared `castle` handlers, also when run as `python -m castle.x`."""
    return logging.getLogger(f"{_ROOT}.{name.rpartition('.')[2]}")


_STYLES = {"DEBUG": "dim", "INFO": "green", "WARNING": "bold yellow", "ERROR": "bold red", "CRITICAL": "bold red"}


class _Handler(logging.Handler):
    """One `time LEVEL message` line per record, unwrapped so commands in messages stay copyable."""

    def __init__(self, console: Console, time_format: str) -> None:
        super().__init__()
        self.console, self.time_format = console, time_format
        self._fmt = logging.Formatter()

    def emit(self, record: logging.LogRecord) -> None:
        line = Text()
        line.append(time.strftime(self.time_format, time.localtime(record.created)) + " ", "dim")
        line.append(f"{record.levelname:<8}", _STYLES.get(record.levelname, ""))
        line.append(record.getMessage())
        if record.exc_info:
            line.append("\n" + self._fmt.formatException(record.exc_info))
        self.console.print(line, soft_wrap=True)


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--log-file", help="also append the log (timestamped, plain text) to this file")


def setup(log_file: str | None = None) -> None:
    """Route the `castle` loggers to the console (and `log_file`), silence known torch noise.

    Idempotent: a repeat call replaces the handlers.
    """
    global _file
    root = logging.getLogger(_ROOT)
    for h in root.handlers[:]:
        root.removeHandler(h)
    if _file is not None:
        _file.close()
    _file = None
    root.setLevel(logging.INFO)
    root.propagate = False
    root.addHandler(_Handler(_console, "%H:%M:%S"))
    if log_file:
        _file = open(log_file, "a", buffering=1, encoding="utf-8")
        root.addHandler(_Handler(Console(file=_file, color_system=None, force_terminal=False), "%Y-%m-%d %H:%M:%S"))
    # (?s): the inductor message starts with a newline, which "." skips by default
    warnings.filterwarnings("ignore", message="(?s).*Online softmax.*")
    warnings.filterwarnings("ignore", message="(?s).*Mismatch dtype between input and weight.*")
    # "Not enough SMs" is a logging record, not a warning
    logging.getLogger("torch._inductor.utils").addFilter(lambda r: "Not enough SMs" not in r.getMessage())


def _emit(*renderables: RenderableType) -> None:
    _console.print(*renderables)
    if _file is not None:
        out = Console(width=80, color_system=None, force_terminal=False)
        with out.capture() as cap:
            out.print(*renderables)
        _file.write("\n".join(ln.rstrip() for ln in cap.get().splitlines()) + "\n")


# ---------------------------------------------------------------- progress bars


class _Rate(ProgressColumn):
    def render(self, task: Any) -> Text:
        s = task.speed
        return Text(f"{s:,.0f} {task.fields['unit']}/s" if s and s >= 100
                    else f"{s:.1f} {task.fields['unit']}/s" if s else "", style="progress.data.speed")


class Bar:
    """One progress bar on the shared console: `with Bar(...) as bar`, then `set`/`advance`/`info`."""

    def __init__(self, desc: str, total: int, unit: str = "item", initial: int = 0) -> None:
        self._p = Progress(
            TextColumn("{task.description}", markup=False), BarColumn(), TaskProgressColumn(),
            TextColumn("{task.completed:,}/{task.total:,}", markup=False),
            TimeElapsedColumn(), TimeRemainingColumn(), _Rate(),
            TextColumn("{task.fields[info]}", markup=False), console=_console)
        self._task = self._p.add_task(desc, total=total, completed=initial, unit=unit, info="")

    def __enter__(self) -> Bar:
        self._p.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._p.stop()

    def set(self, n: int) -> None:
        self._p.update(self._task, completed=n)

    def advance(self, n: int = 1) -> None:
        self._p.advance(self._task, n)

    def info(self, text: str) -> None:
        self._p.update(self._task, info=text)


def _init_progress(arr: Any) -> None:
    global _progress
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the parent, which terminates the pool
    _progress = arr


def tick(points: float = 0.0) -> None:
    """Count one finished item (game) towards the pool_map bar; no-op outside it."""
    if _progress is not None:
        with _progress.get_lock():
            _progress[0] += 1
            _progress[1] += points


def pool_map(fn: Callable[[Any], Any], jobs: list[Any], total: int, desc: str, unit: str = "game",
             score: bool = False) -> list[Any]:
    """`Pool.map` over spawned processes with one progress bar for all of them.

    Workers report progress with `tick()`. `score` shows the points ticked so far.
    """
    ctx = mp.get_context("spawn")
    arr = ctx.Array("d", 2)
    with ctx.Pool(len(jobs), initializer=_init_progress, initargs=(arr,)) as pool, Bar(desc, total, unit) as bar:
        res = pool.map_async(fn, jobs)
        while True:
            res.wait(0.5)
            n, pts = int(arr[0]), arr[1]
            if score and n:
                bar.info(f"score {pts:g}/{n} ({100 * pts / n:.1f} %)")
            bar.set(n)
            if res.ready():
                return res.get()


# ---------------------------------------------------------------- headers and tables


def dur(sec: float) -> str:
    s = int(sec)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s" if m else f"{s}s"


def _rows(rows: Sequence[tuple[str, object]]) -> Padding:
    t = Table(box=None, show_header=False, padding=(0, 2, 0, 0), pad_edge=False)
    t.add_column(style="bold", no_wrap=True)
    t.add_column(overflow="fold")
    for k, v in rows:
        t.add_row(Text(k), Text(str(v)))
    return Padding(t, (0, 0, 0, 2))


def header(title: str, rows: Sequence[tuple[str, object]] = ()) -> None:
    _emit(Rule(Text(title, style="bold cyan"), style="cyan"), _rows(rows))


def summary(title: str, rows: Sequence[tuple[str, object]]) -> None:
    _emit("", Rule(Text(title, style="bold green"), style="green"), _rows(rows), Rule(style="green"))
