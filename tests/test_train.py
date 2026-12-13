import torch

from castle.encode import POLICY_SIZE
from castle.train import legal_mask, wsd_lr


def test_legal_mask_ignores_padding():
    legal = torch.tensor([[5, 7, -1, -1], [0, -1, -1, -1]], dtype=torch.int16)
    m = legal_mask(legal)
    assert m.shape == (2, POLICY_SIZE)
    assert m[0].nonzero().flatten().tolist() == [5, 7]
    assert m[1].nonzero().flatten().tolist() == [0]


def test_wsd_schedule():
    assert wsd_lr(0, 100, 10, 0.2) == 0.1
    assert wsd_lr(50, 100, 10, 0.2) == 1.0
    assert wsd_lr(90, 100, 10, 0.2) == 0.5
    assert wsd_lr(100, 100, 10, 0.2) == 0.0


def test_wdl_kl_is_zero_for_perfect_prediction():
    from castle.train import LossWeights, compute_losses
    t = torch.tensor([[0.7, 0.2, 0.1]])
    s = t * 0.95 + 0.05 / 3
    B = 1
    out = {"policy": torch.zeros(B, POLICY_SIZE), "wdl": s.log(), "q": s.log(), "ml": torch.zeros(B),
           "opp": torch.zeros(B, POLICY_SIZE), "threat": torch.zeros(B, 64)}
    b = {"legal": torch.tensor([[0, -1]]),
         "policy": torch.nn.functional.one_hot(torch.tensor([0]), POLICY_SIZE).float(),
         "wdl": t, "q": t, "ml": torch.tensor([-1.0]), "opp": torch.tensor([-1]),
         "threat": torch.zeros(B, 64), "threat_valid": torch.zeros(B)}
    _, logs = compute_losses(out, b, LossWeights())
    assert abs(logs["wdl_kl"].item()) < 1e-5 and logs["wdl"].item() > 0.5
