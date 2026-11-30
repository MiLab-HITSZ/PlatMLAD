"""ML-Rank2 attack adapted from the MLSA reference implementation."""

from __future__ import annotations

from typing import Any

import torch

from adv_lib.core.constants import L2, OPTIMIZATION, TARGETED, WHITE_BOX
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.multilabel_helpers import (
    build_rank_target_tensors,
    cosine_similarity_score,
    masked_max,
    masked_min,
    resolve_signed_targets,
)
from adv_lib.library.attacks.registry import register_attack
from adv_lib.schemas.attack_request import AttackRequest


@register_attack("ml_rank2")
class MLRank2Attack(BaseAttack):
    """Targeted multi-label Rank2 attack."""

    name = "ml_rank2"
    category = OPTIMIZATION
    attack_setting = WHITE_BOX
    supported_norms = [L2]
    supported_attack_modes = [TARGETED]
    parameter_schema: dict[str, Any] = {
        "binary_search_steps": {"type": "int", "default": 10, "min": 1},
        "learning_rate": {"type": "float", "default": 0.01, "min": 1e-12},
        "initial_const": {"type": "float", "default": 1e5, "min": 1e-12},
        "max_iters": {"type": "int", "default": 1000, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm != L2:
            raise ValidationError("ML-Rank2 only supports L2 norm.")
        if request.attack_mode != TARGETED:
            raise ValidationError("ML-Rank2 currently only supports targeted mode.")

        binary_search_steps = int(request.extra_params.get("binary_search_steps", 10))
        learning_rate = float(request.extra_params.get("learning_rate", 0.01))
        initial_const = float(request.extra_params.get("initial_const", 1e5))
        if binary_search_steps < 1:
            raise ValidationError("binary_search_steps must be greater than or equal to 1.")
        if learning_rate <= 0:
            raise ValidationError("learning_rate must be greater than 0.")
        if initial_const <= 0:
            raise ValidationError("initial_const must be greater than 0.")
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
        original, labels = self._extract_inputs_and_labels(batch)
        target_labels, target_signs = resolve_signed_targets(
            batch=batch,
            request=request,
            device=original.device,
        )
        _, y_tor, a_pos, a_neg, b_pos, b_neg = build_rank_target_tensors(
            labels=labels,
            target_labels=target_labels,
        )

        binary_search_steps = int(request.extra_params.get("binary_search_steps", 10))
        max_iterations = max(int(request.max_iters), 1)
        learning_rate = float(request.extra_params.get("learning_rate", 0.01))
        initial_const = float(request.extra_params.get("initial_const", 1e5))

        clip_min, clip_max = self._get_clip_bounds()
        batch_size = int(original.shape[0])

        imgs_01 = ((original - clip_min) / (clip_max - clip_min)).clamp(0, 1)
        x_tanh = torch.arctanh((imgs_01 * 2 - 1) * 0.999999)

        o_bestl2 = torch.full((batch_size,), 1e10, device=original.device)
        o_bestscore = torch.full((batch_size,), -1e10, device=original.device)
        o_bestattack = original.detach().clone()
        o_bestoutput = torch.zeros_like(target_labels)

        lower_bound = torch.zeros(batch_size, device=original.device)
        upper_bound = torch.full((batch_size,), 1e10, device=original.device)
        const = torch.full((batch_size,), initial_const, device=original.device)

        losses: list[float] = []

        for outer_step in range(1, binary_search_steps + 1):
            self._raise_if_cancelled()

            if binary_search_steps >= 10 and outer_step == binary_search_steps:
                const = upper_bound.clone()
                const[const >= 1e10] = initial_const

            modifier = torch.zeros_like(original).requires_grad_(True)
            optimizer = torch.optim.Adam([modifier], lr=learning_rate)

            bestl2 = torch.full((batch_size,), 1e10, device=original.device)
            bestscore = torch.full((batch_size,), -1e10, device=original.device)
            bestoutput = torch.zeros_like(target_labels)
            prev_loss = 1e6

            for iteration in range(max_iterations):
                self._raise_if_cancelled()

                newimg = (torch.tanh(modifier + x_tanh) + 1) / 2
                newimg = newimg * (clip_max - clip_min) + clip_min
                output = torch.sigmoid(model(newimg))
                recon_orig = (torch.tanh(x_tanh) + 1) / 2 * (clip_max - clip_min) + clip_min
                l2dist = (newimg - recon_orig).pow(2).sum(dim=(1, 2, 3))

                loss_attack = _rank2_objective(
                    output=output,
                    target_signs=target_signs,
                    a_pos=a_pos,
                    a_neg=a_neg,
                    b_pos=b_pos,
                    b_neg=b_neg,
                )
                total_loss = (const * loss_attack).sum() + l2dist.sum()

                optimizer.zero_grad()
                self._raise_if_cancelled()
                total_loss.backward()
                self._raise_if_cancelled()
                optimizer.step()

                check_interval = max(max_iterations // 10, 1)
                if iteration % check_interval == 0:
                    current_loss = total_loss.item()
                    if current_loss > prev_loss * 0.9999:
                        break
                    prev_loss = current_loss

                with torch.no_grad():
                    score = cosine_similarity_score(y_tor, output)
                    improved = score > bestscore
                    tied_but_smaller = score.eq(bestscore) & l2dist.lt(bestl2)
                    mask = improved | tied_but_smaller
                    if torch.any(mask):
                        bestl2[mask] = l2dist[mask]
                        bestscore[mask] = score[mask]
                        bestoutput[mask] = output[mask].detach()

                    overall_improved = score > o_bestscore
                    overall_tied_but_smaller = score.eq(o_bestscore) & l2dist.lt(o_bestl2)
                    overall_mask = overall_improved | overall_tied_but_smaller
                    if torch.any(overall_mask):
                        o_bestl2[overall_mask] = l2dist[overall_mask]
                        o_bestscore[overall_mask] = score[overall_mask]
                        o_bestattack[overall_mask] = newimg[overall_mask].detach()
                        o_bestoutput[overall_mask] = output[overall_mask].detach()

            with torch.no_grad():
                best_predictions = torch.where(bestoutput >= 0.5, 1.0, -1.0)
                for index in range(batch_size):
                    self._raise_if_cancelled()
                    c_val = const[index].item()
                    if bestscore[index] > -1e9 and torch.equal(best_predictions[index], target_signs[index]):
                        upper_bound[index] = min(upper_bound[index].item(), c_val)
                        if upper_bound[index] < 1e9:
                            const[index] = (lower_bound[index] + upper_bound[index]) / 2
                    else:
                        lower_bound[index] = max(lower_bound[index].item(), c_val)
                        if upper_bound[index] < 1e9:
                            const[index] = (lower_bound[index] + upper_bound[index]) / 2
                        else:
                            const[index] = const[index] * 10

            step_loss = total_loss.item() / max(batch_size, 1)
            losses.append(step_loss)
            l2_perturbation = (o_bestattack - original).reshape(batch_size, -1).norm(p=2, dim=1).mean().item()
            progress = self._build_progress_payload(
                current_step=outer_step,
                total_steps=binary_search_steps,
                batch_size=batch_size,
            )
            ctx.metadata["_progress"] = progress
            reporter.report_step(
                step=outer_step,
                loss=step_loss,
                perturbation=l2_perturbation,
                success_rate=None,
                extra={"progress": progress},
            )

        return AttackArtifacts(
            adv_examples=o_bestattack,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "binary_search_steps": binary_search_steps,
                "max_iterations": max_iterations,
            },
        )


def _rank2_objective(
    *,
    output: torch.Tensor,
    target_signs: torch.Tensor,
    a_pos: torch.Tensor,
    a_neg: torch.Tensor,
    b_pos: torch.Tensor,
    b_neg: torch.Tensor,
) -> torch.Tensor:
    del a_neg, b_pos

    positive_mask = target_signs.eq(1.0)
    negative_mask = target_signs.eq(-1.0)
    omega_neg_max = masked_max(output, negative_mask, default=0.5)
    omega_pos_min = masked_min(output, positive_mask, default=0.5)
    rank1_loss = torch.relu(omega_neg_max - omega_pos_min)

    a_pos_mask = a_pos.eq(1.0)
    b_neg_mask = b_neg.eq(1.0)
    max_a_pos = masked_max(output, a_pos_mask, default=0.5)
    min_b_neg = masked_min(output, b_neg_mask, default=0.5)
    rank2_loss = torch.relu(max_a_pos - min_b_neg)
    return rank1_loss + rank2_loss
