import torch

from sm_crack.train import build_model, focal_loss


def test_build_model_returns_binary_head():
    model = build_model(pretrained=False)
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)


def test_focal_loss_zero_for_confident_correct_predictions():
    logits = torch.tensor([[10.0], [-10.0]])
    target = torch.tensor([[1.0], [0.0]])
    loss = focal_loss(logits.squeeze(-1), target.squeeze(-1))
    assert float(loss) < 1e-3


def test_focal_loss_positive_for_incorrect_predictions():
    logits = torch.tensor([10.0, -10.0])
    target = torch.tensor([0.0, 1.0])
    loss = focal_loss(logits, target)
    assert float(loss) > 1.0
