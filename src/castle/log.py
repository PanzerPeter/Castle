"""Shared terminal output: headers, summary tables, durations, noise filters."""
from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

WIDTH = 72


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
