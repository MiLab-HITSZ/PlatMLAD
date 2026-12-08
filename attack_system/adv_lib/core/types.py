"""Internal type aliases and lightweight dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
TensorBatch = dict[str, torch.Tensor]


@dataclass(slots=True)
class ModelBundle:
    """Resolved model plus provider metadata surfaced to the engine."""

    model: torch.nn.Module
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AttackArtifacts:
    """Outputs produced by an attack before the engine builds the final result."""

    adv_examples: torch.Tensor
    losses: list[float] = field(default_factory=list)
    intermediate_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
