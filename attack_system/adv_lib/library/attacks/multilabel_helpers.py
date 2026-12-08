"""Shared helpers for targeted multi-label attacks."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

from adv_lib.library.utils.losses import resolve_target_labels
from adv_lib.schemas.attack_request import AttackRequest


def resolve_signed_targets(
    *,
    batch: dict[str, torch.Tensor],
    request: AttackRequest,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve target labels and return both {0,1} and {-1,+1} forms."""

    target_labels = resolve_target_labels(
        batch=batch,
        request=request,
        device=device,
    )
    target_signs = target_labels.mul(2.0).sub(1.0)
    return target_labels, target_signs


def build_rank_target_tensors(
    *,
    labels: torch.Tensor,
    target_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the auxiliary tensors used by ML-Rank1/2 losses."""

    labels_sign = labels.mul(2.0).sub(1.0)
    target_sign = target_labels.mul(2.0).sub(1.0)

    a_pos = ((labels_sign != target_sign) & (labels_sign == 1.0)).to(dtype=labels.dtype)
    a_neg = ((labels_sign != target_sign) & (labels_sign == -1.0)).to(dtype=labels.dtype)
    b_pos = ((labels_sign == target_sign) & (labels_sign == 1.0)).to(dtype=labels.dtype)
    b_neg = ((labels_sign == target_sign) & (labels_sign == -1.0)).to(dtype=labels.dtype)
    y_tor = (-2.0 * a_pos) + (-1.0 * b_neg) + (1.0 * b_pos) + (2.0 * a_neg)
    return target_sign, y_tor, a_pos, a_neg, b_pos, b_neg


def cosine_similarity_score(reference: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Compute a stable cosine similarity used for candidate ranking."""

    return F.cosine_similarity(reference, output, dim=1, eps=1e-12)


def masked_max(values: torch.Tensor, mask: torch.Tensor, *, default: float) -> torch.Tensor:
    """Compute a masked max with a fallback when the mask is empty."""

    masked = values.masked_fill(~mask, float("-inf"))
    result = masked.max(dim=1).values
    default_tensor = torch.full_like(result, float(default))
    return torch.where(mask.any(dim=1), result, default_tensor)


def masked_min(values: torch.Tensor, mask: torch.Tensor, *, default: float) -> torch.Tensor:
    """Compute a masked min with a fallback when the mask is empty."""

    masked = values.masked_fill(~mask, float("inf"))
    result = masked.min(dim=1).values
    default_tensor = torch.full_like(result, float(default))
    return torch.where(mask.any(dim=1), result, default_tensor)


def compute_probability_jacobian(
    *,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    num_labels: int,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Jacobian of sigmoid probabilities wrt inputs."""

    if cancel_callback is not None:
        cancel_callback()
    inputs = inputs.detach().clone().requires_grad_(True)
    probabilities = torch.sigmoid(model(inputs))
    gradients: list[torch.Tensor] = []

    for label_index in range(num_labels):
        if cancel_callback is not None:
            cancel_callback()
        grad_outputs = torch.zeros_like(probabilities)
        grad_outputs[:, label_index] = 1.0
        gradient = torch.autograd.grad(
            outputs=probabilities,
            inputs=inputs,
            grad_outputs=grad_outputs,
            retain_graph=label_index < num_labels - 1,
            create_graph=False,
            allow_unused=False,
        )[0]
        gradients.append(gradient.detach())

    if cancel_callback is not None:
        cancel_callback()
    stacked_gradients = torch.stack(gradients, dim=1)
    return stacked_gradients, probabilities.detach()
