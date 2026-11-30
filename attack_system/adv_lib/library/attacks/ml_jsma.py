"""ML-JSMA attack adapted from the MLSA reference implementation."""

from __future__ import annotations

from typing import Any

import torch

from adv_lib.core.constants import L0, OPTIMIZATION, TARGETED, WHITE_BOX
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.multilabel_helpers import compute_probability_jacobian, resolve_signed_targets
from adv_lib.library.attacks.registry import register_attack
from adv_lib.schemas.attack_request import AttackRequest


@register_attack("ml_jsma")
class MLJSMAAttack(BaseAttack):
    """Targeted multi-label JSMA attack."""

    name = "ml_jsma"
    category = OPTIMIZATION
    attack_setting = WHITE_BOX
    supported_norms = [L0]
    supported_attack_modes = [TARGETED]
    parameter_schema: dict[str, Any] = {
        "theta": {"type": "float", "default": 1.0, "min": 1e-12},
        "gamma": {"type": "int", "default": 10, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm != L0:
            raise ValidationError("ML-JSMA only supports L0 norm.")
        if request.attack_mode != TARGETED:
            raise ValidationError("ML-JSMA currently only supports targeted mode.")

        theta = float(request.extra_params.get("theta", 1.0))
        gamma = int(request.extra_params.get("gamma", 10))
        if theta <= 0:
            raise ValidationError("theta must be greater than 0.")
        if gamma < 1:
            raise ValidationError("gamma must be greater than or equal to 1.")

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
        target_labels, _ = resolve_signed_targets(
            batch=batch,
            request=request,
            device=original.device,
        )

        theta = float(request.extra_params.get("theta", 1.0))
        gamma = max(int(request.extra_params.get("gamma", 10)), 1)
        batch_size = int(original.shape[0])
        num_labels = int(target_labels.shape[1])
        num_features = int(original[0].numel())
        features_per_step = max(num_features // 100, 1)

        sample = original.detach().clone()
        losses: list[float] = []

        with torch.no_grad():
            current = (torch.sigmoid(model(sample)) >= 0.5).to(dtype=target_labels.dtype)

        for step in range(1, gamma + 1):
            self._raise_if_cancelled()
            if torch.all(current.eq(target_labels)):
                break

            gradients, _ = compute_probability_jacobian(
                model=model,
                inputs=sample,
                num_labels=num_labels,
                cancel_callback=self._raise_if_cancelled,
            )
            stalled = torch.zeros(batch_size, dtype=torch.bool, device=sample.device)

            for sample_index in range(batch_size):
                self._raise_if_cancelled()
                if current[sample_index].eq(target_labels[sample_index]).all():
                    continue

                y_difference = target_labels[sample_index] - current[sample_index]
                jacobian = gradients[sample_index].reshape(num_labels, -1).transpose(0, 1)
                target_mask = y_difference.ne(0)
                other_mask = ~target_mask

                target_contrib = torch.zeros(jacobian.size(0), device=jacobian.device)
                other_contrib = torch.zeros(jacobian.size(0), device=jacobian.device)
                if torch.any(target_mask):
                    target_contrib = (jacobian[:, target_mask] * y_difference[target_mask]).sum(dim=1)
                if torch.any(other_mask):
                    other_contrib = jacobian[:, other_mask].sum(dim=1)

                saliency = torch.where(
                    target_contrib < 0,
                    torch.zeros_like(target_contrib),
                    target_contrib - other_contrib,
                )
                positive_mask = saliency > 0
                if not torch.any(positive_mask):
                    stalled[sample_index] = True
                    continue

                selected_count = min(features_per_step, int(positive_mask.sum().item()))
                values, indices = torch.topk(saliency, k=selected_count)
                positive_indices = indices[values > 0]
                if positive_indices.numel() == 0:
                    stalled[sample_index] = True
                    continue

                flat_sample = sample[sample_index].reshape(-1)
                flat_sample[positive_indices] = flat_sample[positive_indices] + theta

            sample = self._clamp(sample)
            with torch.no_grad():
                current = (torch.sigmoid(model(sample)) >= 0.5).to(dtype=target_labels.dtype)

            remaining_mismatch = current.ne(target_labels).sum(dim=1).to(dtype=torch.float32).mean().item()
            l0_perturbation = (
                (sample - original).reshape(batch_size, -1).ne(0).sum(dim=1).to(dtype=torch.float32).mean().item()
            )
            losses.append(remaining_mismatch)
            progress = self._build_progress_payload(
                current_step=step,
                total_steps=gamma,
                batch_size=batch_size,
            )
            ctx.metadata["_progress"] = progress
            reporter.report_step(
                step=step,
                loss=remaining_mismatch,
                perturbation=l0_perturbation,
                success_rate=current.eq(target_labels).all(dim=1).to(dtype=torch.float32).mean().item(),
                extra={"progress": progress},
            )

            if torch.all(stalled | current.eq(target_labels).all(dim=1)):
                break

        return AttackArtifacts(
            adv_examples=sample,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "theta": theta,
                "gamma": gamma,
            },
        )
