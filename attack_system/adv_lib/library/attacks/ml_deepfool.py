"""ML-DeepFool attack adapted from the MLSA reference implementation.

This implementation keeps the original targeted multi-label formulation:
each sample is iteratively pushed across the 0.5 decision boundary toward
the requested target label vector.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from adv_lib.core.constants import L2, OPTIMIZATION, TARGETED, WHITE_BOX
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.registry import register_attack
from adv_lib.library.utils.losses import resolve_target_labels
from adv_lib.schemas.attack_request import AttackRequest


@register_attack("ml_deepfool")
class MLDeepFoolAttack(BaseAttack):
    """Targeted multi-label DeepFool attack."""

    name = "ml_deepfool"
    category = OPTIMIZATION
    attack_setting = WHITE_BOX
    supported_norms = [L2]
    supported_attack_modes = [TARGETED]
    parameter_schema: dict[str, Any] = {
        "max_iters": {"type": "int", "default": 20, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm != L2:
            raise ValidationError("ML-DeepFool only supports L2 norm.")
        if request.attack_mode != TARGETED:
            raise ValidationError("ML-DeepFool currently only supports targeted mode.")
        if int(request.max_iters) < 1:
            raise ValidationError("max_iters must be greater than or equal to 1.")

        lower, upper = self._get_clip_bounds()
        if lower >= upper:
            raise ValidationError("clip_bounds must satisfy lower < upper.")

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        ctx = self._require_context()
        request = ctx.request
        original, _ = self._extract_inputs_and_labels(batch)
        target_labels = resolve_target_labels(batch=batch, request=request, device=original.device)
        target_signs = target_labels.mul(2.0).sub(1.0)

        max_iterations = max(int(request.max_iters), 1)
        batch_size = int(original.shape[0])
        num_labels = int(target_labels.shape[1])

        adv_examples = original.detach().clone()
        best_adv = adv_examples.detach().clone()

        with torch.no_grad():
            initial_probs = torch.sigmoid(model(adv_examples))
        current = torch.where(initial_probs >= 0.5, 1.0, -1.0)
        original_signs = current.clone()

        losses: list[float] = []
        total_perturbation = torch.zeros_like(adv_examples)

        for step in range(1, max_iterations + 1):
            self._raise_if_cancelled()

            if torch.all(current == target_signs):
                break

            gradients, probabilities = _compute_jacobian(
                model=model,
                inputs=adv_examples,
                num_labels=num_labels,
                cancel_callback=self._raise_if_cancelled,
            )

            for sample_index in range(batch_size):
                self._raise_if_cancelled()
                if torch.all(current[sample_index] == target_signs[sample_index]):
                    continue

                target = target_signs[sample_index]
                c = -target * 0.5
                w = gradients[sample_index].reshape(num_labels, -1).transpose(0, 1)
                f = probabilities[sample_index]
                p_matrix = w * (-target)
                q_vector = (c - (-target * f)).reshape(-1, 1)

                nonzero_mask = p_matrix.pow(2).sum(dim=0) > 0
                if not torch.any(nonzero_mask):
                    continue

                p_matrix = p_matrix[:, nonzero_mask]
                q_vector = q_vector[nonzero_mask]

                gram = p_matrix.transpose(0, 1) @ p_matrix
                try:
                    delta_r = p_matrix @ torch.linalg.solve(gram, q_vector)
                except RuntimeError:
                    continue

                total_perturbation[sample_index] = total_perturbation[sample_index] + delta_r.reshape_as(
                    adv_examples[sample_index]
                )

            adv_examples = self._clamp(original + total_perturbation)

            with torch.no_grad():
                compare_probs = torch.sigmoid(model(adv_examples))
            compare_signs = torch.where(compare_probs >= 0.5, 1.0, -1.0)

            previous_match_count = current.eq(target_signs).sum(dim=1)
            current_match_count = compare_signs.eq(target_signs).sum(dim=1)
            candidate_norm = (adv_examples - original).reshape(batch_size, -1).norm(p=2, dim=1)
            best_norm = (best_adv - original).reshape(batch_size, -1).norm(p=2, dim=1)

            improved = current_match_count > previous_match_count
            same_but_smaller = (current_match_count == previous_match_count) & (candidate_norm < best_norm)
            update_mask = improved | same_but_smaller
            if torch.any(update_mask):
                best_adv[update_mask] = adv_examples[update_mask].detach()
                current[update_mask] = compare_signs[update_mask]

            attack_successes = current.ne(original_signs).any(dim=1).sum().item()
            mean_l2 = candidate_norm.mean().item()
            losses.append(mean_l2)
            progress = self._build_progress_payload(
                current_step=step,
                total_steps=max_iterations,
                batch_size=batch_size,
            )
            ctx.metadata["_progress"] = progress
            reporter.report_step(
                step=step,
                loss=mean_l2,
                perturbation=mean_l2,
                success_rate=float(attack_successes / max(batch_size, 1)),
                extra={"progress": progress},
            )

        return AttackArtifacts(
            adv_examples=self._clamp(best_adv),
            losses=losses,
            metadata={"attack_category": self.category, "max_iterations": max_iterations},
        )


def _compute_jacobian(
    *,
    model: torch.nn.Module,
    inputs: torch.Tensor,
    num_labels: int,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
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
