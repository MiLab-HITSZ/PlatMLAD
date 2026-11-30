"""Momentum Iterative FGSM for multi-label white-box attacks."""

from __future__ import annotations

import torch

from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import GradientAttack
from adv_lib.library.attacks.registry import register_attack


@register_attack("mifgsm")
class MIFGSMAttack(GradientAttack):
    """Momentum iterative FGSM adapted to multi-label BCE objectives."""

    name = "mifgsm"

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        request = self._require_context().request
        original, labels = self._extract_inputs_and_labels(batch)
        adv_inputs = original.detach().clone()
        momentum_buffer = torch.zeros_like(adv_inputs)

        losses: list[float] = []
        reduction_dims = tuple(range(1, adv_inputs.ndim))
        for step in range(1, request.max_iters + 1):
            self._raise_if_cancelled()
            adv_inputs = adv_inputs.detach().requires_grad_(True)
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
            mean_abs = gradient.abs().mean(dim=reduction_dims, keepdim=True).clamp_min(1e-12)
            normalized_gradient = gradient / mean_abs
            momentum_buffer = request.momentum * momentum_buffer + normalized_gradient

            adv_inputs = adv_inputs.detach() + request.step_size * momentum_buffer.sign()
            adv_inputs = self._project(original, adv_inputs)

            loss_value = float(loss.item())
            losses.append(loss_value)
            self._record_step(
                reporter=reporter,
                step=step,
                total_steps=request.max_iters,
                loss=loss_value,
                model=model,
                batch=batch,
                labels=labels,
                original=original,
                adv_inputs=adv_inputs,
            )

        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=losses,
            metadata={"attack_category": self.category, "momentum": request.momentum},
        )
