"""Success-evaluator abstractions for multi-label attacks."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from adv_lib.core.constants import TARGETED
from adv_lib.core.exceptions import ValidationError
from adv_lib.schemas.attack_request import AttackRequest


class BaseSuccessEvaluator(ABC):
    """Abstract success evaluator for multi-label attack runs."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def binarize(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert logits into multi-hot predictions with a configurable threshold."""

        return (torch.sigmoid(logits) >= self.threshold).to(dtype=logits.dtype)

    @abstractmethod
    def evaluate(
        self,
        *,
        clean_logits: torch.Tensor,
        adv_logits: torch.Tensor,
        labels: torch.Tensor,
        request: AttackRequest,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return a boolean success tensor of shape ``(batch_size,)``."""


class ThresholdSuccessEvaluator(BaseSuccessEvaluator):
    """Default multi-label evaluator based on thresholded predictions."""

    def evaluate(
        self,
        *,
        clean_logits: torch.Tensor,
        adv_logits: torch.Tensor,
        labels: torch.Tensor,
        request: AttackRequest,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        adv_predictions = self.binarize(adv_logits)
        if request.attack_mode == TARGETED:
            target_labels = batch.get("target_labels")
            if target_labels is None:
                raw_targets = request.extra_params.get("target_labels")
                if raw_targets is None:
                    raise ValidationError(
                        "定向攻击需要在 batch 或 request.extra_params 中提供 target_labels。"
                    )
                target_labels = torch.as_tensor(
                    raw_targets,
                    device=adv_logits.device,
                    dtype=adv_predictions.dtype,
                )
            return adv_predictions.eq(target_labels.to(adv_predictions.dtype)).all(dim=1)

        clean_predictions = self.binarize(clean_logits)
        return adv_predictions.ne(clean_predictions).any(dim=1)
