"""Projection helpers for adversarial perturbations."""

from __future__ import annotations

import torch

from adv_lib.core.constants import L2, LINF
from adv_lib.core.exceptions import ValidationError


def clamp_inputs(inputs: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    """Clamp inputs to the valid input range."""

    lower, upper = bounds
    return inputs.clamp(min=lower, max=upper)


def project_lp(
    *,
    original: torch.Tensor,
    perturbed: torch.Tensor,
    epsilon: float,
    norm: str,
    bounds: tuple[float, float],
) -> torch.Tensor:
    """Project a perturbation back into the requested norm ball."""

    delta = perturbed - original
    if norm == LINF:
        delta = delta.clamp(min=-epsilon, max=epsilon)
    elif norm == L2:
        flat_delta = delta.view(delta.size(0), -1)
        norms = flat_delta.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        factors = torch.clamp(epsilon / norms, max=1.0)
        flat_delta = flat_delta * factors
        delta = flat_delta.view_as(delta)
    else:
        raise ValidationError(f"投影操作暂不支持范数类型 '{norm}'。")

    return clamp_inputs(original + delta, bounds)
