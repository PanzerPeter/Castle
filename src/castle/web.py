"""Browser UIs (Flask play page, stdlib live view, board and rules from CDN).

    castle-web --ckpt checkpoints/v2/sup/latest.pt    play the engine, http://127.0.0.1:8000
    castle-selfplay loop ... --watch               live self-play boards, http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import chess
from flask import Flask, jsonify, render_template, request

from . import log

logger = log.get(__name__)

_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/chessground@9.2.1/assets/chessground.base.css">
<link rel="stylesheet" href="https://unpkg.com/chessground@9.2.1/assets/chessground.brown.css">
<link rel="stylesheet" href="https://unpkg.com/chessground@9.2.1/assets/chessground.cburnett.css">
<style>
 :root{--bg:#141517;--panel:#1d1f23;--panel2:#25282d;--line:#33373d;--fg:#e8e6e3;--mute:#8d939b;
  --accent:#d9a55b;--win:#f2f0ec;--loss:#2a2b2e;--ok:#7fb069;--bad:#d1665a}
 *{box-sizing:border-box} html,body{margin:0;background:var(--bg);color:var(--fg);
  font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
 h1{font-size:15px;font-weight:600;letter-spacing:.04em;margin:0}
 h1 span{color:var(--accent)} .mute{color:var(--mute)} .mono{font-family:ui-monospace,"JetBrains Mono",monospace}
 .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
 button,select,input{font:inherit;color:var(--fg);background:var(--panel2);border:1px solid var(--line);
  border-radius:8px;padding:7px 12px} button{cursor:pointer;transition:background .15s,border-color .15s}
 button:hover:not(:disabled){border-color:var(--accent)} button:disabled{opacity:.45;cursor:default}
 button.primary{background:var(--accent);color:#1a1408;border-color:var(--accent);font-weight:600}
 .board{aspect-ratio:1;position:relative} .board>.cg{position:absolute;inset:0}
 cg-board{border-radius:4px}
 .wdl{display:flex;height:8px;border-radius:4px;overflow:hidden;background:var(--panel2)}
 .wdl i{display:block;height:100%;transition:width .3s} .wdl .w{background:var(--win)}
 .wdl .d{background:#77797d} .wdl .l{background:#0b0b0c}
</style></head><body>
"""

WATCH_PAGE = _HEAD.replace("{title}", "CASTLE self-play") + r"""<style>
 header{position:sticky;top:0;z-index:10;background:var(--bg);border-bottom:1px solid var(--line);
  display:flex;gap:22px;align-items:center;padding:12px 20px;flex-wrap:wrap}
 .pill{padding:3px 10px;border-radius:99px;background:var(--panel2);border:1px solid var(--line);font-size:12px}
 .pill.live{border-color:var(--ok);color:var(--ok)} .pill.idle{border-color:var(--accent);color:var(--accent)}
 .pill.dead{border-color:var(--bad);color:var(--bad)}
 .kv{display:flex;gap:6px;align-items:baseline} .kv b{font-weight:600}
 .ctl{margin-left:auto;display:flex;gap:10px;align-items:center}
 main{padding:18px 20px} .worker{margin-bottom:22px} .worker h2{font-size:13px;font-weight:600;margin:0 0 10px;
  display:flex;gap:14px;align-items:baseline} .worker h2 .bar{flex:1;max-width:260px;height:4px;background:var(--panel2);
  border-radius:2px;overflow:hidden} .worker h2 .bar i{display:block;height:100%;background:var(--accent);transition:width .4s}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(var(--size,200px),1fr));gap:12px}
 /* The GPU is busy training: keep the page cheap to composite. chessground's base CSS gives every piece its
    own layer (will-change), ~2000 layers for 64 boards, and pieces are %-positioned so they need no hint. */
 .cg-wrap piece,.cg-wrap square{will-change:auto !important}
 .wdl i,.worker h2 .bar i{transition:none}
 .tile{overflow:hidden;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:7px;contain:layout paint style}
 .tile .meta{display:flex;justify-content:space-between;font-size:11px;color:var(--mute);margin:0 2px 5px}
 .tile .wdl{height:4px;margin-top:6px} .tile.idle{opacity:.45}
 .recent{display:flex;gap:3px;flex-wrap:wrap} .recent span{font-size:10px;padding:1px 5px;border-radius:4px;background:var(--panel2)}
 #hist{display:flex;gap:4px;align-items:flex-end;height:26px}
 #hist i{width:7px;border-radius:2px;background:var(--mute)} #hist i.p{background:var(--ok)}
 .empty{color:var(--mute);padding:60px;text-align:center}
</style>
<header>
 <h1><span>CASTLE</span> <span class="mute" style="font-weight:400">self-play</span></h1>
 <span class="pill" id="phase">connecting</span>
 <span class="kv"><span class="mute">gen</span><b id="gen">-</b></span>
 <span class="kv"><span class="mute">phase time</span><b id="since">-</b></span>
 <span class="kv"><span class="mute">games</span><b id="games">-</b></span>
 <span class="kv"><span class="mute">rate</span><b id="rate">-</b></span>
 <span class="kv" title="gate score per generation, green = promoted"><span class="mute">gates</span><span id="hist"></span></span>
 <div class="ctl"><label class="mute">boards/worker <select id="limit"><option>4</option><option selected>8</option>
  <option>12</option></select></label>
  <label class="mute">size <input id="size" type="range" min="120" max="420" value="200"></label></div>
</header>
<main id="main"><div class="empty">waiting for self-play workers…</div></main>
<script type="module">
import {Chessground} from "https://esm.sh/chessground@9.2.1";
const $ = id => document.getElementById(id);
const tiles = new Map();  // "w0:3" -> {el, cg, meta, wdl}
const workers = new Map(); // "w0" -> {el, grid, title}
let inflight = false, lastOk = 0, lastKey = '', lastData, sizeRaf = 0;
// pieces are %-positioned and chessground has a ResizeObserver, so resizing is a pure CSS change (one per frame)
$('size').oninput = e => { const v = e.target.value; cancelAnimationFrame(sizeRaf);
  sizeRaf = requestAnimationFrame(() => document.documentElement.style.setProperty('--size', v + 'px')); };
$('limit').onchange = () => lastData && render(lastData);  // render() adds and drops tiles by itself
// Boards are only built and updated while near the viewport; off-screen tiles keep the latest state pending.
const io = new IntersectionObserver(es => { for (const e of es){ const t = e.target._t; t.vis = e.isIntersecting; paint(t); } },
  {rootMargin: '400px'});
function paint(t){
  const b = t.b; if (!t.vis || t.fen === b.fen) return;
  t.fen = b.fen;
  t.cg ||= Chessground(t.el.querySelector('.cg'), {viewOnly: true, coordinates: false,
    animation: {enabled: false}, highlight: {lastMove: true, check: true}});
  t.cg.set({fen: b.fen, lastMove: b.last ? [b.last.slice(0,2), b.last.slice(2,4)] : undefined,
            check: false, turnColor: b.fen.split(' ')[1] === 'w' ? 'white' : 'black'});
}
const dur = s => { s = Math.max(0, s|0); const h = s/3600|0, m = (s%3600)/60|0;
  return h ? `${h}h ${String(m).padStart(2,'0')}m` : `${m}m ${String(s%60).padStart(2,'0')}s`; };
function worker(id){
  let w = workers.get(id);
  if (!w){
    const el = document.createElement('section'); el.className = 'worker';
    el.innerHTML = `<h2><span>${id}</span><span class="mute prog"></span><span class="bar"><i></i></span>`
                 + `<span class="recent"></span></h2><div class="grid"></div>`;
    const main = $('main'); if (!workers.size) main.innerHTML = '';
    el.dataset.id = id; const after = [...main.children].find(n => n.dataset.id > id);
    main.insertBefore(el, after || null);
    w = {el, grid: el.querySelector('.grid'), prog: el.querySelector('.prog'), bar: el.querySelector('.bar i'),
         recent: el.querySelector('.recent')};
    workers.set(id, w);
  }
  return w;
}
function tile(w, key){
  let t = tiles.get(key);
  if (!t){
    const el = document.createElement('div'); el.className = 'tile';
    el.innerHTML = `<div class="meta"><span class="slot"></span><span class="ply"></span></div><div class="board"><div class="cg"></div></div>`
                 + `<div class="wdl"><i class="w"></i><i class="l" style="flex:1"></i></div>`;
    w.grid.appendChild(el);
    t = {el, slot: el.querySelector('.slot'), ply: el.querySelector('.ply'), w: el.querySelector('.w'), fen: '',
         vis: false, txt: '', b: null};
    el._t = t; io.observe(el); tiles.set(key, t);
  }
  return t;
}
function render(d){
  const st = d.status || {}, ph = st.phase || 'starting', live = ph === 'self-play';
  const stale = Date.now() / 1000 - (d.updated || 0) > 15 && live;
  $('phase').textContent = stale ? 'self-play (no updates)' : ph;
  $('phase').className = 'pill ' + (stale ? 'dead' : live ? 'live' : 'idle');
  $('gen').textContent = st.gen ?? '-'; $('since').textContent = st.since ? dur(Date.now()/1000 - st.since) : '-';
  let done = 0, total = 0, rate = 0;
  const limit = +$('limit').value, seen = new Set();
  for (const wk of d.workers){
    done += wk.done; total += wk.total; rate += wk.per_min;
    const w = worker(wk.id);
    w.prog.textContent = `${wk.done}/${wk.total} games`; w.bar.style.width = (100 * wk.done / Math.max(1, wk.total)) + '%';
    const rec = wk.recent.slice(0, 12).map(r => `<span title="${r.plies} plies">${r.result}</span>`).join('');
    if (w.rec !== rec) { w.rec = rec; w.recent.innerHTML = rec; }
    for (const b of wk.boards.slice(0, limit)){
      const key = wk.id + ':' + b.slot; seen.add(key);
      const t = tile(w, key);
      t.b = b; paint(t);
      const txt = `${b.slot}|ply ${b.ply} · ${(b.q > 0 ? '+' : '') + b.q.toFixed(2)}`;
      if (t.txt !== txt){ t.txt = txt; t.slot.textContent = '#' + b.slot; t.ply.textContent = txt.split('|')[1];
        t.w.style.width = (50 + 50 * b.q) + '%'; }
      t.el.classList.toggle('idle', !live);
    }
  }
  for (const [k, t] of tiles) if (!seen.has(k)) { io.unobserve(t.el); t.cg?.destroy(); t.el.remove(); tiles.delete(k); }
  for (const [k, w] of workers) if (!d.workers.some(x => x.id === k)) { w.el.remove(); workers.delete(k); }
  if (!workers.size) $('main').innerHTML = `<div class="empty">${live ? 'waiting for self-play workers…'
    : 'phase: ' + ph + '. boards return at the next self-play phase.'}</div>`;
  $('games').textContent = total ? `${done}/${total}` : '-'; $('rate').textContent = total ? rate.toFixed(1) + '/min' : '-';
  $('hist').innerHTML = (st.history || []).map(h =>
    `<i class="${h.promoted ? 'p' : ''}" style="height:${Math.max(3, 26 * (h.gate_score ?? 1))}px" `
    + `title="gen ${h.gen}: ${h.gate_score == null ? 'no gate' : (100 * h.gate_score).toFixed(1) + ' %'}"></i>`).join('');
}
async function poll(){
  if (!inflight && !document.hidden){
    inflight = true;
    try {
      const d = await (await fetch('/api/live', {cache: 'no-store'})).json(), key = d.updated + '|' + $('limit').value;
      lastData = d;
      if (key !== lastKey || d.status.phase !== 'self-play') { lastKey = key; render(d); }  // skip identical snapshots
      lastOk = Date.now();
    }
    catch { if (Date.now() - lastOk > 3000){ $('phase').textContent = 'disconnected'; $('phase').className = 'pill dead'; } }
    inflight = false;
  }
  setTimeout(poll, 1000);
}
poll();
</script></body></html>
"""


class EngineService:
    def __init__(self, ckpt: str, device: str, max_playouts: int) -> None:
        from .model import load_checkpoint
        from .search import CACHE_SIZE, Evaluator

        model, _ = load_checkpoint(ckpt, "cpu")
        self.evaluator = Evaluator(model, device, cache_size=CACHE_SIZE)
        self.max_playouts = max_playouts
        self.lock = threading.Lock()

    def move(self, moves: list[str], playouts: int) -> dict[str, Any]:
        from .search import MAX_PLAYOUTS, MIN_PLAYOUTS, MCTS, Budget, SearchConfig, run
        from .uci import q_to_cp

        board = chess.Board()
        for u in moves:
            board.push_uci(u)
        if board.is_game_over(claim_draw=True):
            return {"error": "game over"}
        with self.lock:
            t = MCTS(board, SearchConfig(leaves_per_step=16), self.evaluator)
            base = max(1, min(playouts, self.max_playouts))
            run([t], self.evaluator, Budget.adaptive_playouts(base, MIN_PLAYOUTS, min(MAX_PLAYOUTS, self.max_playouts)))
        best = t.best_move()
        wdl = t.root_wdl()
        if board.turn == chess.BLACK:
            wdl = wdl[::-1]
        q_white = float(wdl[0] - wdl[2])
        return {"move": best.uci(), "san": board.san(best),
                "wdl_white": [round(float(x), 3) for x in wdl],
                "cp_white": q_to_cp(q_white), "nodes": t.n,
                "pv": board.variation_san(t.principal_variation(8))}


def make_app(service: EngineService) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index() -> str:
        return render_template("play.html")

    @app.post("/api/move")
    def move() -> Any:
        req = request.get_json(silent=True) or {}
        try:
            moves = [str(m) for m in req.get("moves", [])][:1000]
            return jsonify(service.move(moves, int(req.get("playouts", 800))))
        except (ValueError, KeyError, TypeError) as e:
            return jsonify({"error": str(e)}), 400

    return app


def read_live(live: Path) -> dict[str, Any]:
    """Merge the self-play workers' snapshot files and the loop's status file."""
    def load(f: Path) -> Any:
        try:
            return json.loads(f.read_text())
        except (OSError, ValueError):  # missing, or replaced between glob and read
            return None

    workers, updated = [], 0.0
    for f in sorted(live.glob("w*.json")):
        d = load(f)
        if d:
            workers.append({"id": f.stem, **d})
            updated = max(updated, f.stat().st_mtime)
    return {"status": load(live / "status.json") or {}, "workers": workers, "updated": updated}


def serve_watch(live: Path, host: str, port: int) -> ThreadingHTTPServer:
    """Serve the live self-play view from a daemon thread."""
    cache: dict[str, Any] = {"sig": None, "body": b""}

    def cached() -> bytes:  # re-merge and re-encode only when a snapshot file changed
        sig = [(f.name, f.stat().st_mtime_ns) for f in live.glob("*.json")]
        if sig != cache["sig"]:
            cache["sig"], cache["body"] = sig, json.dumps(read_live(live), separators=(",", ":")).encode()
        return cache["body"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body, ctype = WATCH_PAGE.encode(), "text/html; charset=utf-8"
            elif self.path == "/api/live":
                body, ctype = cached(), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("live self-play view: http://%s:%d", host, server.server_address[1])
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description="Browser UI to play against the engine.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-playouts", type=int, default=20000)
    log.add_args(ap)
    args = ap.parse_args()
    log.setup(args.log_file)
    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    service = EngineService(args.ckpt, args.device, args.max_playouts)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logger.info("open http://%s:%d", args.host, args.port)
    make_app(service).run(args.host, args.port, threaded=True)


if __name__ == "__main__":
    main()
