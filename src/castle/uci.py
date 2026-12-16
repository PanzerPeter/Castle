"""UCI engine: plays in Cute Chess, Arena, BanksiaGUI, cutechess-cli, lichess-bot.

    castle-uci --ckpt checkpoints/v2/sup/latest.pt
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from typing import Any, TextIO

import chess

from .search import (CACHE_SIZE, MAX_PLAYOUTS, MIN_PLAYOUTS, MCTS, UNBOUNDED, Budget, Evaluator, SearchConfig,
                     run)

NAME = "CASTLE"


def q_to_cp(q: float) -> int:
    """Expected value in [-1, 1] -> centipawns (Leela's mapping)."""
    q = max(-0.9999, min(0.9999, q))
    return int(round(90 * math.tan(1.5637541897 * q)))


class Engine:
    def __init__(self, ckpt: str | None, device: str, out: TextIO = sys.stdout) -> None:
        self.out = out
        self.opts: dict[str, Any] = {
            "Checkpoint": ckpt or "", "Device": device, "Playouts": 800, "MinPlayouts": MIN_PLAYOUTS,
            "MaxPlayouts": MAX_PLAYOUTS, "LeavesPerStep": 16, "CPuct": 1.745, "PolicyTemp": 1.0, "PlanK": 0,
            "MoveOverheadMs": 50, "CacheSize": CACHE_SIZE,
        }
        self.evaluator: Evaluator | None = None
        self.loaded_ckpt = ""
        self.board = chess.Board()
        self.tree: MCTS | None = None
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def send(self, line: str) -> None:
        self.out.write(line + "\n")
        self.out.flush()

    # ------------------------------------------------------------ setup

    def ensure_loaded(self) -> None:
        from .model import load_checkpoint

        ck = str(self.opts["Checkpoint"])
        if not ck:
            raise RuntimeError("set the Checkpoint option (or pass --ckpt)")
        if self.evaluator is None or ck != self.loaded_ckpt:
            model, _ = load_checkpoint(ck, "cpu")
            self.evaluator = Evaluator(model, str(self.opts["Device"]), cache_size=int(self.opts["CacheSize"]))
            self.loaded_ckpt = ck
            self.tree = None
        self.evaluator.cache_size = int(self.opts["CacheSize"])

    def search_config(self) -> SearchConfig:
        return SearchConfig(cpuct_init=float(self.opts["CPuct"]),
                            policy_temp=float(self.opts["PolicyTemp"]),
                            leaves_per_step=int(self.opts["LeavesPerStep"]),
                            plan_k=int(self.opts["PlanK"]))

    def set_position(self, tokens: list[str]) -> None:
        if not tokens:
            return
        if tokens[0] == "startpos":
            board, rest = chess.Board(), tokens[1:]
        elif tokens[0] == "fen":
            fen_end = tokens.index("moves") if "moves" in tokens else len(tokens)
            board, rest = chess.Board(" ".join(tokens[1:fen_end])), tokens[fen_end:]
        else:
            return
        if rest and rest[0] == "moves":
            for u in rest[1:]:
                board.push_uci(u)
        self.board = board

    def _tree_for(self, board: chess.Board) -> MCTS:
        """Reuse the previous tree when the new position extends its game."""
        assert self.evaluator is not None
        cfg = self.search_config()
        t = self.tree
        if t is not None and t.board.root().fen() == board.root().fen():
            known = len(t.board.move_stack)
            if board.move_stack[:known] == t.board.move_stack:
                for m in board.move_stack[known:]:
                    t.advance(m)
                t.cfg = cfg
                return t
        return MCTS(board, cfg, self.evaluator)

    # ------------------------------------------------------------ go

    def budget(self, args: dict[str, int], turn: chess.Color) -> Budget:
        """Search budget for this move.

        movetime and nodes are exact. Clock play plans a share of the remaining
        time and may extend an unstable search up to that share times
        MaxPlayouts / Playouts, never past a quarter of the clock. Without limits
        the search adapts between MinPlayouts and MaxPlayouts around Playouts.
        """
        overhead = int(self.opts["MoveOverheadMs"]) / 1000
        if "movetime" in args:
            return Budget.timed(max(0.01, args["movetime"] / 1000 - overhead))
        if "nodes" in args:
            return Budget.fixed(args["nodes"])
        if "infinite" in args:
            return Budget.fixed(UNBOUNDED)
        base, lo, hi = int(self.opts["Playouts"]), int(self.opts["MinPlayouts"]), int(self.opts["MaxPlayouts"])
        tkey, ikey = ("wtime", "winc") if turn == chess.WHITE else ("btime", "binc")
        if tkey in args:
            remaining = args[tkey] / 1000
            inc = args.get(ikey, 0) / 1000
            mtg = args.get("movestogo", 30)
            planned = max(0.01, min(remaining / max(mtg, 1) + 0.75 * inc, remaining / 4) - overhead)
            hard = min(planned * max(hi, base) / max(base, 1), remaining / 4 - overhead)
            return Budget.adaptive_time(planned, hard, lo)
        return Budget.adaptive_playouts(base, lo, hi)

    def go(self, tokens: list[str]) -> None:
        args: dict[str, int] = {}
        i = 0
        while i < len(tokens):
            key = tokens[i]
            if key == "infinite":
                args["infinite"] = 1
                i += 1
            elif i + 1 < len(tokens) and tokens[i + 1].lstrip("-").isdigit():
                args[key] = int(tokens[i + 1])
                i += 2
            else:
                i += 1
        self.ensure_loaded()
        board = self.board.copy()
        budget = self.budget(args, board.turn)
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._search, args=(board, budget, "infinite" in args), daemon=True)
        self.thread.start()

    def _search(self, board: chess.Board, budget: Budget, infinite: bool) -> None:
        assert self.evaluator is not None
        t = self._tree_for(board)
        self.tree = t
        start = time.time()
        last_info = [start]
        start_n = t.n

        def stop() -> bool:
            now = time.time()
            if now - last_info[0] > 0.5:
                last_info[0] = now
                self.info(t, now - start, t.n - start_n)
            return self.stop_event.is_set()

        if t.terminal is None:
            run([t], self.evaluator, budget, stop)
        while infinite and not self.stop_event.is_set():  # UCI: wait for "stop" on go infinite
            time.sleep(0.01)
        self.info(t, time.time() - start, t.n - start_n)
        if not t.expanded:
            self.send("bestmove 0000")
            return
        best = t.best_move()
        self.send(f"bestmove {best.uci()}")

    def info(self, t: MCTS, elapsed: float, new_nodes: int) -> None:
        if not t.expanded:
            return
        wdl = t.root_wdl()
        q = float(wdl[0] - wdl[2])
        pv = t.principal_variation()
        nps = int(new_nodes / max(elapsed, 1e-3))
        permille = " ".join(str(int(round(1000 * x))) for x in wdl)
        self.send(f"info depth {len(pv)} nodes {t.n} nps {nps} time {int(elapsed * 1000)} "
                  f"score cp {q_to_cp(q)} wdl {permille} pv {' '.join(m.uci() for m in pv)}")

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    # ------------------------------------------------------------ loop

    def handle(self, line: str) -> bool:
        tokens = line.strip().split()
        if not tokens:
            return True
        cmd = tokens[0]
        if cmd == "uci":
            self.send(f"id name {NAME}")
            self.send("id author castle")
            o = self.opts
            self.send(f"option name Checkpoint type string default {o['Checkpoint'] or '<empty>'}")
            self.send(f"option name Device type string default {o['Device']}")
            self.send("option name Playouts type spin default 800 min 1 max 100000000")
            self.send(f"option name MinPlayouts type spin default {MIN_PLAYOUTS} min 1 max 100000000")
            self.send(f"option name MaxPlayouts type spin default {MAX_PLAYOUTS} min 1 max 100000000")
            self.send("option name LeavesPerStep type spin default 16 min 1 max 256")
            self.send("option name CPuct type string default 1.745")
            self.send("option name PolicyTemp type string default 1.0")
            self.send("option name PlanK type spin default 0 min 0 max 16")
            self.send("option name MoveOverheadMs type spin default 50 min 0 max 5000")
            self.send(f"option name CacheSize type spin default {CACHE_SIZE} min 0 max 100000000")
            self.send("uciok")
        elif cmd == "isready":
            try:
                if self.opts["Checkpoint"]:
                    self.ensure_loaded()
            except Exception as e:  # report but stay alive, GUIs expect readyok
                self.send(f"info string load failed: {e}")
            self.send("readyok")
        elif cmd == "setoption" and "name" in tokens:
            ni = tokens.index("name")
            vi = tokens.index("value") if "value" in tokens else len(tokens)
            name = " ".join(tokens[ni + 1:vi])
            value = " ".join(tokens[vi + 1:])
            for k in self.opts:
                if k.lower() == name.lower():
                    self.opts[k] = value if k in ("Checkpoint", "Device", "CPuct", "PolicyTemp") else int(value)
                    if k == "Checkpoint" and value == "<empty>":
                        self.opts[k] = ""
        elif cmd == "ucinewgame":
            self.stop()
            self.tree = None
            self.board = chess.Board()
        elif cmd == "position":
            self.stop()
            self.set_position(tokens[1:])
        elif cmd == "go":
            self.stop()
            try:
                self.go(tokens[1:])
            except Exception as e:
                self.send(f"info string error: {e}")
                self.send("bestmove 0000")
        elif cmd == "stop":
            self.stop()
        elif cmd == "quit":
            self.stop()
            return False
        elif cmd == "d":
            self.send(str(self.board))
            self.send(f"fen {self.board.fen()}")
        return True


def main() -> None:
    ap = argparse.ArgumentParser(description="UCI engine.")
    ap.add_argument("--ckpt", help="checkpoint to load (or set the Checkpoint UCI option)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    eng = Engine(args.ckpt, args.device)
    for line in sys.stdin:
        if not eng.handle(line):
            break


if __name__ == "__main__":
    main()
