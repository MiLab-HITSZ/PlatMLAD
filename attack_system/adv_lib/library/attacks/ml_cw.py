"""ML-CW (Multi-Label Carlini-Wagner L2) attack for multi-label classification.

Adapted from:
  Hu et al., "Showing Many Labels in Multi-label Classification Models:
  An Empirical Study of Adversarial Examples", 2019.

Key differences from gradient-sign attacks (FGSM/PGD):
  - Optimization-based: uses Adam optimizer in tanh-space (box constraints via
    reparameterization rather than projection).
  - Binary search over constant c balances attack loss vs. L2 distance.
  - Multi-label CW hinge loss: per-label max(0, -y*(sigmoid(logit)-0.5)-kappa)
    pushes each label output to the correct side of the 0.5 decision boundary.
"""

from __future__ import annotations

from typing import Any

import torch

from adv_lib.core.constants import L2, OPTIMIZATION, TARGETED, WHITE_BOX
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.registry import register_attack
from adv_lib.library.utils.losses import resolve_target_labels
from adv_lib.schemas.attack_request import AttackRequest


@register_attack("ml_cw")
class MLCWAttack(BaseAttack):
    """Multi-Label Carlini-Wagner L2 attack."""

    name = "ml_cw"
    category = OPTIMIZATION
    attack_setting = WHITE_BOX
    supported_norms = [L2]
    supported_attack_modes = [TARGETED]
    parameter_schema: dict[str, Any] = {
        "binary_search_steps": {"type": "int", "default": 10, "min": 1},
        "learning_rate": {"type": "float", "default": 0.01, "min": 1e-12},
        "initial_const": {"type": "float", "default": 1e5, "min": 1e-12},
        "confidence": {"type": "float", "default": 0.0, "min": 0},
    }

    def validate_params(self, request: AttackRequest) -> None:
        """Validate ML-CW specific constraints."""

        if request.norm != L2:
            raise ValidationError("ML-CW only supports L2 norm.")
        if request.attack_mode != TARGETED:
            raise ValidationError("ML-CW currently only supports targeted mode.")

        binary_search_steps = int(request.extra_params.get("binary_search_steps", 10))
        learning_rate = float(request.extra_params.get("learning_rate", 0.01))
        initial_const = float(request.extra_params.get("initial_const", 1e5))
        confidence = float(request.extra_params.get("confidence", 0.0))

        if binary_search_steps < 1:
            raise ValidationError("binary_search_steps must be greater than or equal to 1.")
        if learning_rate <= 0:
            raise ValidationError("learning_rate must be greater than 0.")
        if initial_const <= 0:
            raise ValidationError("initial_const must be greater than 0.")
        if confidence < 0:
            raise ValidationError("confidence must be greater than or equal to 0.")

        lower, upper = self._get_clip_bounds()
        if lower >= upper:
            raise ValidationError("clip_bounds must satisfy lower < upper.")

    # ------------------------------------------------------------------
    # Core attack loop
    # ------------------------------------------------------------------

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

        # ---- CW hyper-parameters (from extra_params) ----
        binary_search_steps = int(request.extra_params.get("binary_search_steps", 10))
        max_iterations = max(int(request.max_iters), 1)
        learning_rate = float(request.extra_params.get("learning_rate", 0.01))
        initial_const = float(request.extra_params.get("initial_const", 1e5))
        confidence = float(request.extra_params.get("confidence", 0.0))

        clip_min, clip_max = self._get_clip_bounds()
        batch_size = original.shape[0]
        num_labels = labels.shape[1]
        device = original.device

        # ---- Resolve target labels ----
        target_labels = resolve_target_labels(
            batch=batch,
            request=request,
            device=device,
        )

        # Convert {0, 1} -> {-1, +1} for the CW hinge formulation.
        y_target = target_labels * 2.0 - 1.0

        # ---- Tanh-space reparameterization (enforces box constraints) ----
        imgs_01 = ((original - clip_min) / (clip_max - clip_min)).clamp(0, 1)
        x_tanh = torch.arctanh((imgs_01 * 2 - 1) * 0.999999)

        # ---- Per-sample tracking ----
        o_bestl2 = torch.full((batch_size,), 1e10, device=device)
        o_bestscore = torch.full((batch_size,), -1.0, device=device)
        o_bestattack = original.detach().clone()

        # ---- Binary-search state for constant c ----
        lower_bound = torch.zeros(batch_size, device=device)
        upper_bound = torch.full((batch_size,), 1e10, device=device)
        CONST = torch.full((batch_size,), initial_const, device=device)

        losses: list[float] = []

        for outer_step in range(1, binary_search_steps + 1):
            self._raise_if_cancelled()

            # On the very last step (when there are enough steps), re-run with
            # the best upper-bound found so far.
            if binary_search_steps >= 10 and outer_step == binary_search_steps:
                CONST = upper_bound.clone()
                CONST[CONST >= 1e10] = initial_const

            # Fresh modifier + optimizer for each binary-search round.
            modifier = torch.zeros_like(original).requires_grad_(True)
            optimizer = torch.optim.Adam([modifier], lr=learning_rate)

            bestl2 = torch.full((batch_size,), 1e10, device=device)
            bestscore = torch.full((batch_size,), -1.0, device=device)
            prev_loss = 1e6

            for iteration in range(max_iterations):
                self._raise_if_cancelled()

                # Reconstruct adversarial image from tanh-space.
                newimg = (torch.tanh(modifier + x_tanh) + 1) / 2
                newimg = newimg * (clip_max - clip_min) + clip_min

                # Model outputs raw logits; apply sigmoid for [0,1] outputs.
                output = torch.sigmoid(model(newimg))

                # L2 distance between adversarial and original.
                recon_orig = (torch.tanh(x_tanh) + 1) / 2 * (clip_max - clip_min) + clip_min
                l2dist = (newimg - recon_orig).pow(2).sum(dim=(1, 2, 3))

                # Multi-label CW hinge loss per sample.
                hinge = torch.clamp(-y_target * (output - 0.5) - confidence, min=0)
                loss_attack = hinge.sum(dim=1)  # (batch_size,)

                total_loss = (CONST * loss_attack).sum() + l2dist.sum()

                optimizer.zero_grad()
                self._raise_if_cancelled()
                total_loss.backward()
                self._raise_if_cancelled()
                optimizer.step()

                # Early stopping: if loss barely improves, skip remaining iters.
                check_interval = max(max_iterations // 10, 1)
                if iteration % check_interval == 0:
                    cur = total_loss.item()
                    if cur > prev_loss * 0.9999:
                        break
                    prev_loss = cur

                # Track best adversarial per sample.
                with torch.no_grad():
                    score = ((output - 0.5) * y_target >= 0).float().sum(dim=1)
                    for i in range(batch_size):
                        self._raise_if_cancelled()
                        if score[i] == num_labels and l2dist[i] < bestl2[i]:
                            bestl2[i] = l2dist[i]
                            bestscore[i] = score[i]
                        if score[i] == num_labels and l2dist[i] < o_bestl2[i]:
                            o_bestl2[i] = l2dist[i]
                            o_bestscore[i] = score[i]
                            o_bestattack[i] = newimg[i].detach()

            # ---- Binary-search update for c ----
            with torch.no_grad():
                for i in range(batch_size):
                    self._raise_if_cancelled()
                    c_val = CONST[i].item()
                    if bestscore[i] == num_labels:
                        # Attack succeeded: try smaller c (less distortion).
                        upper_bound[i] = min(upper_bound[i].item(), c_val)
                        if upper_bound[i] < 1e9:
                            CONST[i] = (lower_bound[i] + upper_bound[i]) / 2
                    else:
                        # Attack failed: need larger c.
                        lower_bound[i] = max(lower_bound[i].item(), c_val)
                        if upper_bound[i] < 1e9:
                            CONST[i] = (lower_bound[i] + upper_bound[i]) / 2
                        else:
                            CONST[i] = CONST[i] * 10

            # ---- Report this binary-search step ----
            step_loss = total_loss.item() / max(batch_size, 1)
            losses.append(step_loss)

            l2_perturbation = (
                (o_bestattack - original).pow(2).sum(dim=(1, 2, 3)).sqrt().mean().item()
            )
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
