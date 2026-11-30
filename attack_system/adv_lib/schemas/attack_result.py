"""Schema returned by the engine after an attack finishes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch


def _serialize_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: _serialize_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    return value


@dataclass(slots=True)
class AttackResult:
    """Structured attack outputs that remain easy to serialize later."""

    attack_name: str
    attack_mode: str
    success_rate: float
    clean_examples: torch.Tensor
    adv_examples: torch.Tensor
    labels: torch.Tensor
    adv_labels: torch.Tensor
    losses: list[float] = field(default_factory=list)
    perturbation_norms: dict[str, Any] = field(default_factory=dict)
    time_cost: float = 0.0
    intermediate_records: list[dict[str, Any]] = field(default_factory=list)
    batch_previews: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    successful_image_count: int = 0
    processed_image_count: int = 0
    processed_batch_count: int = 0
    total_batch_count: int = 0
    dataset_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert tensors and nested objects into JSON-friendly values."""

        return _serialize_value(asdict(self))

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert the result into a lightweight payload for API task polling."""

        batch_size = int(self.clean_examples.shape[0]) if self.clean_examples.ndim > 0 else 1
        perturbation_summary = {
            key: self.perturbation_norms.get(key)
            for key in ("linf_mean", "l2_mean", "l1_mean", "l0_mean", "rmsd_mean")
            if key in self.perturbation_norms
        }
        return {
            "attack_name": self.attack_name,
            "attack_mode": self.attack_mode,
            "success_rate": self.success_rate,
            "successful_image_count": self.successful_image_count,
            "batch_size": batch_size,
            "processed_image_count": self.processed_image_count,
            "processed_batch_count": self.processed_batch_count,
            "total_batch_count": self.total_batch_count,
            "dataset_size": self.dataset_size,
            "clean_shape": list(self.clean_examples.shape),
            "adv_shape": list(self.adv_examples.shape),
            "label_shape": list(self.labels.shape),
            "num_steps": len(self.losses),
            "losses": list(self.losses),
            "perturbation_norms": _serialize_value(perturbation_summary),
            "time_cost": self.time_cost,
            "metrics": _serialize_value(self.metrics),
            "logs": list(self.logs),
            "intermediate_record_count": len(self.intermediate_records),
            "batch_previews": _serialize_value(self.batch_previews),
        }
