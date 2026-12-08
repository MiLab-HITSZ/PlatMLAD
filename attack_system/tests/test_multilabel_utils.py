import pytest


torch = pytest.importorskip("torch")

from adv_lib.schemas.attack_request import AttackRequest
from adv_lib.library.utils.losses import compute_signed_loss, get_default_loss_fn
from adv_lib.library.utils.projection import project_lp


def test_untargeted_loss_is_positive_bce() -> None:
    logits = torch.tensor([[0.2, -0.1]], dtype=torch.float32)
    labels = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    request = AttackRequest(attack_name="fgsm")

    loss = compute_signed_loss(
        logits=logits,
        labels=labels,
        request=request,
        batch={"inputs": torch.zeros(1, 1), "labels": labels},
        loss_fn=get_default_loss_fn(),
    )

    assert loss.item() > 0


def test_targeted_loss_flips_optimization_direction() -> None:
    logits = torch.tensor([[0.2, -0.1]], dtype=torch.float32)
    labels = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    target_labels = torch.tensor([[0.0, 1.0]], dtype=torch.float32)
    request = AttackRequest(attack_name="fgsm", attack_mode="targeted")

    loss = compute_signed_loss(
        logits=logits,
        labels=labels,
        request=request,
        batch={"inputs": torch.zeros(1, 1), "labels": labels, "target_labels": target_labels},
        loss_fn=get_default_loss_fn(),
    )

    assert loss.item() < 0


def test_projection_keeps_linf_constraint() -> None:
    original = torch.zeros((1, 1, 2, 2), dtype=torch.float32)
    perturbed = torch.ones_like(original)

    projected = project_lp(
        original=original,
        perturbed=perturbed,
        epsilon=0.25,
        norm="L_inf",
        bounds=(0.0, 1.0),
    )

    assert torch.max(torch.abs(projected - original)).item() <= 0.250001