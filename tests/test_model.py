import torch

from castle.encode import N_GLOB_FEAT, N_SQ_FEAT, POLICY_SIZE
from castle.model import ChessNet, DepthAttention, ModelConfig, RotationVQ, param_groups

SMALL = dict(d=64, layers=4, heads=4)


def _inputs(B=3):
    torch.manual_seed(0)
    sq = torch.randint(0, 3, (B, 64, N_SQ_FEAT), dtype=torch.uint8)
    glob = torch.randint(0, 3, (B, N_GLOB_FEAT), dtype=torch.uint8)
    return sq, glob


def test_attnres_zero_query_is_uniform_mean():
    da = DepthAttention(8)
    src = [torch.randn(2, 3, 8) for _ in range(4)]
    h = da(src, [torch.ones(2, 3)] * 4)
    assert torch.allclose(h, torch.stack(src).mean(0), atol=1e-6)


def test_rotation_trick_forward_and_gradient():
    e = torch.randn(16, 8, requires_grad=True)
    q = torch.randn(16, 8)
    out = RotationVQ.rotate(e, q)
    assert torch.allclose(out, q, atol=1e-5)  # forward value is the code
    g = torch.randn(16, 8)
    out.backward(g)
    assert not torch.allclose(e.grad, g)  # not straight-through
    # rotation preserves norm, so |grad_e| = (|q| / |e|) |g|
    ratio = e.grad.norm(dim=-1) / g.norm(dim=-1)
    assert torch.allclose(ratio, q.norm(dim=-1) / e.norm(dim=-1), atol=1e-4)


def test_vq_uses_codes_from_tiny_inputs():
    torch.manual_seed(0)
    vq = RotationVQ(64, 32).train()
    centers = torch.randn(16, 32)
    for _ in range(200):
        c = torch.randint(0, 16, (256,))
        vq((centers[c] + 0.1 * torch.randn(256, 32)) * 0.01)
    _, idx, _ = vq.eval()(centers)
    assert idx.unique().numel() >= 14


def test_shapes_all_variants_and_backward():
    sq, glob = _inputs()
    for cfg in (ModelConfig(**SMALL), ModelConfig(**SMALL, residual="prenorm", ffn="swiglu"),
                ModelConfig(**SMALL, attnres_block=1, plan_codes=16)):
        m = ChessNet(cfg)
        pv = torch.randint(-1, POLICY_SIZE, (3, 8))
        out = m(sq, glob, pv)
        assert out["policy"].shape == (3, POLICY_SIZE)
        assert out["opp"].shape == (3, POLICY_SIZE)
        assert out["wdl"].shape == (3, 3) and out["threat"].shape == (3, 64)
        if cfg.plan_codes:
            assert out["plan_recon"].shape == (3, cfg.plan_plies, POLICY_SIZE)
        sum(v.float().sum() for v in out.values() if v.is_floating_point()).backward()


def test_inference_path_matches_training_path():
    sq, glob = _inputs()
    for block in (1, 3, 4):
        m = ChessNet(ModelConfig(**SMALL, attnres_block=block)).eval()
        for p in m.trunk.depth.parameters():
            p.data.normal_()  # non-uniform depth attention
        with torch.no_grad():
            fast = m(sq, glob)["policy"]
        slow = m(sq, glob)["policy"]
        assert torch.allclose(fast, slow, atol=1e-4)


def test_param_groups_partition():
    m = ChessNet(ModelConfig(**SMALL, plan_codes=8))
    mu, de, nd = param_groups(m)
    all_ids = [id(p) for p in m.parameters()]
    got = [id(p) for p in mu + de + nd]
    assert sorted(got) == sorted(all_ids)
    assert all(p.ndim == 2 for p in mu)
    assert all(id(p) not in {id(x) for x in mu} for p in m.trunk.depth.parameters())


def test_v1_checkpoint_loads_with_geometry_bias(tmp_path):
    from dataclasses import asdict

    from castle.model import load_checkpoint

    # A v1 config has geo_gate and no smolgen keys; the bias must be built and loaded.
    v1 = ChessNet(ModelConfig(**SMALL, smolgen=False, geo=True))
    cfg = {k: v for k, v in asdict(v1.cfg).items() if not k.startswith("smolgen") and k != "geo"}
    torch.save({"config": {**cfg, "geo_gate": True}, "model": v1.state_dict()}, tmp_path / "v1.pt")
    model, _ = load_checkpoint(tmp_path / "v1.pt")
    assert model.trunk.subs[0].geo is not None and model.trunk.smol_gen is None
    sq, glob = _inputs()
    v1.eval(), model.eval()
    assert torch.equal(v1.infer(sq, glob)["policy"], model.infer(sq, glob)["policy"])
