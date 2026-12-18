import numpy as np

from castle.data import SelfPlayStream
from castle.model import ChessNet, ModelConfig, save_checkpoint
from castle.selfplay import SelfPlayConfig, _calibrate_resign, generate


def test_ply_capped_games_mask_moves_left_and_window_counts_positions(tmp_path):
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, ChessNet(ModelConfig(d=32, layers=1, heads=2)))
    buf = tmp_path / "buf"
    # No game can end in 2 plies, so every game hits the ply cap and is adjudicated.
    cfg = SelfPlayConfig(concurrent=2, playouts_full=4, playouts_fast=2, p_full=1.0, max_plies=2, chunk_games=1)
    stats = generate(str(ckpt), str(buf), 3, cfg, 0, "t", "cpu")
    assert stats["games"] == 3 and stats["positions"] == 6
    assert sorted(p.name for p in buf.iterdir()) == ["t_0000.npz", "t_0001.npz", "t_0002.npz"]  # no .tmp left
    assert all((np.load(p)["ml"] == -1).all() for p in buf.iterdir())

    one_chunk = SelfPlayStream(buf, 4, window=1)._load()  # newest chunk already covers 1 position
    assert len(one_chunk["ml"]) == 2
    assert len(SelfPlayStream(buf, 4, window=10**6)._load()["ml"]) == 6


def test_resign_calibration_tightens_only_on_evidence():
    state: dict = {}
    _calibrate_resign(state, {"would_resign": 10, "false_resign": 5}, -0.95)
    assert "resign_q" not in state  # too few samples
    _calibrate_resign(state, {"would_resign": 40, "false_resign": 1}, -0.95)
    assert "resign_q" not in state  # 2.5 % is acceptable
    _calibrate_resign(state, {"would_resign": 40, "false_resign": 4}, -0.95)
    assert abs(state["resign_q"] + 0.97) < 1e-9
    _calibrate_resign(state, {"would_resign": 40, "false_resign": 4}, -0.99)
    assert state["resign_q"] == -1.0


def test_rejected_gate_resets_training_weights_but_keeps_step(tmp_path):
    import torch

    from castle.selfplay import _reset_weights

    latest, best = tmp_path / "latest.pt", tmp_path / "best.pt"
    torch.save({"model": {"w": torch.ones(2)}, "step": 7, "optim": ["state"]}, latest)
    torch.save({"model": {"w": torch.zeros(2)}, "step": 3}, best)
    _reset_weights(latest, best)
    ck = torch.load(latest, weights_only=False)
    assert torch.equal(ck["model"]["w"], torch.zeros(2))
    assert ck["step"] == 7 and ck["optim"] == ["state"]


def test_stockfish_labels_replace_only_the_value_target(tmp_path):
    from pathlib import Path

    import pytest

    from castle.selfplay import label_values

    sf = Path("tools/stockfish/stockfish-linux-x86-64-universal")
    if not sf.is_file():
        pytest.skip("Stockfish not installed")
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, ChessNet(ModelConfig(d=32, layers=1, heads=2)))
    buf = tmp_path / "buf"
    cfg = SelfPlayConfig(concurrent=2, playouts_full=4, playouts_fast=2, p_full=1.0, max_plies=2, chunk_games=1)
    generate(str(ckpt), str(buf), 2, cfg, 0, "t", "cpu")
    files = sorted(buf.glob("*.npz"))
    before = [dict(np.load(f)) for f in files]
    assert all((b["wdl"] == [0, 1, 0]).all() for b in before)  # ply-capped: one-hot draws

    label_values(files, str(sf), 2000, 2)
    for f, b in zip(files, before):
        a = dict(np.load(f))
        assert a.keys() == b.keys()
        assert np.allclose(a["wdl"].sum(1), 1) and (a["wdl"].max(1) < 1).all()  # graded, not one-hot
        assert all((a[k] == b[k]).all() for k in a if k != "wdl")
    assert len(SelfPlayStream(buf, 4, window=10**6)._load()["fen"]) == 4
