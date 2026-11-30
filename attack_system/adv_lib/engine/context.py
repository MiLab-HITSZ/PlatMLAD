"""Runtime context shared by the engine and individual attacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from adv_lib.core.types import LossFn
from adv_lib.schemas.attack_request import AttackRequest


@dataclass(slots=True)
class AttackContext:
    """Per-run context used by attacks to access runtime services."""

    request: AttackRequest
    device: torch.device
    evaluator: Any
    loss_fn: LossFn
    input_bounds: tuple[float, float] = (0.0, 1.0)
    metadata: dict[str, Any] = field(default_factory=dict)