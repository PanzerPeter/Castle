import json
import urllib.request

from castle.model import ChessNet, ModelConfig, save_checkpoint
from castle.selfplay import SelfPlayConfig, generate
from castle.web import serve_watch

SMALL = dict(d=32, layers=1, heads=2)


def test_generate_writes_live_view_and_server_merges(tmp_path):
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, ChessNet(ModelConfig(**SMALL)))
    live = tmp_path / "live"
    live.mkdir()
    cfg = SelfPlayConfig(concurrent=3, playouts_full=4, playouts_fast=2, max_plies=6, chunk_games=2)
    stats = generate(str(ckpt), str(tmp_path / "buf"), 5, cfg, 0, "t", "cpu", str(live / "w0.json"))
    assert stats["games"] == 5
    (live / "w1.json").write_text("{broken")  # a half-visible file must be skipped, not crash the view

    server = serve_watch(live, "127.0.0.1", 0)
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        d = json.loads(urllib.request.urlopen(base + "/api/live").read())
        assert "chessground" in urllib.request.urlopen(base + "/").read().decode()
    finally:
        server.shutdown()
    [w] = d["workers"]
    assert w["id"] == "w0" and w["done"] == w["total"] == 5 and w["boards"] == []
    assert len(w["recent"]) == 5 and {r["result"] for r in w["recent"]} <= {"1-0", "1/2", "0-1"}
