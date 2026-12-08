"""Loss helpers specialized for multi-label attacks."""

from __future__ import annotations

import torch

from adv_lib.core.constants import TARGETED
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import LossFn
from adv_lib.schemas.attack_request import AttackRequest


def get_default_loss_fn() -> LossFn:
    """Return the default loss used by stage-one multi-label attacks."""

    return torch.nn.BCEWithLogitsLoss()


def resolve_target_labels(
    *,
    batch: dict[str, torch.Tensor],
    request: AttackRequest,
    device: torch.device,
) -> torch.Tensor:
    """Resolve target labels from the batch or request extra parameters."""

    target_labels = batch.get("target_labels")
    if target_labels is not None:
        return target_labels.to(device=device, dtype=torch.float32)

    raw_targets = request.extra_params.get("target_labels")
    if raw_targets is None:
        raise ValidationError(
            "定向多标签攻击需要在 batch 或 request.extra_params 中提供 target_labels。"
        )
    return torch.as_tensor(raw_targets, device=device, dtype=torch.float32)


def compute_signed_loss(
    *,
    logits: torch.Tensor,
    labels: torch.Tensor,
    request: AttackRequest,
    batch: dict[str, torch.Tensor],
    loss_fn: LossFn,
) -> torch.Tensor:
    """Return the optimization objective used by gradient-based attacks.

    Untargeted attacks maximize BCE loss on the original multi-hot labels.
    Targeted attacks minimize BCE loss toward the target labels, which is
    equivalent here to maximizing the negative target loss.
    """

    labels = labels.float()
    if request.attack_mode == TARGETED:
        target_labels = resolve_target_labels(
            batch=batch,
            request=request,
            device=logits.device,
        )
        return -loss_fn(logits, target_labels)
    return loss_fn(logits, labels)
