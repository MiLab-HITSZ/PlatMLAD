"""Fast Gradient Sign Method for multi-label white-box attacks."""

from __future__ import annotations

import torch

from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import GradientAttack
from adv_lib.library.attacks.registry import register_attack


@register_attack("fgsm")
class FGSMAttack(GradientAttack):
    """One-step multi-label FGSM attack."""

    name = "fgsm"

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        self._raise_if_cancelled()
        original, labels = self._extract_inputs_and_labels(batch)
        adv_inputs = original.detach().clone().requires_grad_(True)

        model.zero_grad(set_to_none=True)
        loss = self._compute_signed_loss(
            model=model,
            adv_inputs=adv_inputs,
            labels=labels,
            batch=batch,
        )
        self._raise_if_cancelled()
        loss.backward()
        self._raise_if_cancelled()

        gradient = adv_inputs.grad.detach()
        adv_inputs = adv_inputs.detach() + self._require_context().request.epsilon * gradient.sign()
        adv_inputs = self._project(original, adv_inputs)

        loss_value = float(loss.item())
        self._record_step(
            reporter=reporter,
            step=1,
            total_steps=1,
            loss=loss_value,
            model=model,
            batch=batch,
            labels=labels,
            original=original,
            adv_inputs=adv_inputs,
        )
        self._raise_if_cancelled()

        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=[loss_value],
            metadata={"attack_category": self.category},
        )
