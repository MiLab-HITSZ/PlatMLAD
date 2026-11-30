"""Base classes and helpers for multi-label attack implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

from adv_lib.core.constants import GRADIENT, LINF, TARGETED, UNTARGETED, WHITE_BOX
from adv_lib.core.exceptions import TaskCancelledError, ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.context import AttackContext
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.utils.losses import compute_signed_loss
from adv_lib.library.utils.projection import project_lp
from adv_lib.schemas.attack_request import AttackRequest


class BaseAttack(ABC):
    """Abstract base class for all stage-one attacks."""

    name = "base"
    category = GRADIENT
    attack_setting = WHITE_BOX
    progress_mode = "steps"
    supported_norms = [LINF]
    supported_attack_modes = [UNTARGETED, TARGETED]
    parameter_schema: dict[str, Any] = {}

    def __init__(self, *, clip_bounds: tuple[float, float] | None = None) -> None:
        self.context: AttackContext | None = None
        self.clip_bounds = clip_bounds

    def setup(self, context: AttackContext) -> None:
        self.context = context
        if self.clip_bounds is None:
            self.clip_bounds = context.input_bounds

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm not in self.supported_norms:
            raise ValidationError(
                f"攻击算法 '{self.name}' 仅支持范数 {self.supported_norms}，当前收到 '{request.norm}'。"
            )
        if request.epsilon < 0:
            raise ValidationError("epsilon 必须大于或等于 0。")
        if request.step_size is None or request.step_size < 0:
            raise ValidationError("step_size 必须大于或等于 0。")
        lower, upper = self._get_clip_bounds()
        if lower >= upper:
            raise ValidationError("clip_bounds 必须满足下界小于上界。")

    def _require_context(self) -> AttackContext:
        if self.context is None:
            raise RuntimeError("运行攻击前必须先调用 Attack.setup()。")
        return self.context

    def _get_clip_bounds(self) -> tuple[float, float]:
        if self.clip_bounds is None:
            raise RuntimeError("clip_bounds 尚未完成解析，请先调用 setup()。")
        return self.clip_bounds

    def _clamp(self, inputs: torch.Tensor) -> torch.Tensor:
        lower, upper = self._get_clip_bounds()
        return inputs.clamp(min=lower, max=upper)

    def _extract_inputs_and_labels(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return batch["inputs"], batch["labels"].float()

    def _compute_signed_loss(
        self,
        *,
        model: torch.nn.Module,
        adv_inputs: torch.Tensor,
        labels: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        context = self._require_context()
        logits = model(adv_inputs)
        return compute_signed_loss(
            logits=logits,
            labels=labels,
            request=context.request,
            batch=batch,
            loss_fn=context.loss_fn,
        )

    def _project(self, original: torch.Tensor, adv_inputs: torch.Tensor) -> torch.Tensor:
        context = self._require_context()
        return project_lp(
            original=original,
            perturbed=adv_inputs,
            epsilon=context.request.epsilon,
            norm=context.request.norm,
            bounds=self._get_clip_bounds(),
        )

    def _linf_perturbation(self, original: torch.Tensor, adv_inputs: torch.Tensor) -> float:
        return (adv_inputs - original).detach().abs().amax().item()

    def _record_step(
        self,
        *,
        reporter: BaseReporter,
        step: int,
        total_steps: int,
        loss: float,
        model: torch.nn.Module,
        batch: dict[str, torch.Tensor],
        labels: torch.Tensor,
        original: torch.Tensor,
        adv_inputs: torch.Tensor,
    ) -> None:
        context = self._require_context()
        progress = self._build_progress_payload(
            current_step=step,
            total_steps=total_steps,
            batch_size=int(original.shape[0]),
        )
        context.metadata["_progress"] = progress
        # 成功率不再逐步计算，由引擎在当前批次完整迭代完成后统一计算并推送，
        # 避免每步额外做一次前向推理带来的性能开销。
        reporter.report_step(
            step=step,
            loss=loss,
            perturbation=self._linf_perturbation(original, adv_inputs),
            success_rate=None,
            extra={"progress": progress},
        )

    def _build_progress_payload(
        self,
        *,
        current_step: int,
        total_steps: int,
        batch_size: int,
    ) -> dict[str, Any]:
        context = self._require_context()
        safe_total = max(int(total_steps), 1)
        safe_step = min(max(int(current_step), 0), safe_total)
        current_batch = max(int(context.metadata.get("_current_batch_index", 1)), 1)
        total_batches = max(int(context.metadata.get("_total_batches", 1)), 1)
        completed_images = max(int(context.metadata.get("_completed_images", 0)), 0)
        target_image_count = max(int(context.metadata.get("_target_image_count", batch_size)), 0)
        ratio = (((current_batch - 1) * safe_total) + safe_step) / (total_batches * safe_total)
        return {
            "current_batch": current_batch,
            "total_batches": total_batches,
            "current_step": safe_step,
            "total_steps": safe_total,
            "batch_size": max(int(batch_size), 1),
            "parallel_image_count": max(int(batch_size), 1),
            "completed_images": completed_images,
            "target_image_count": target_image_count,
            "progress_percent": round(ratio * 100.0, 2),
            "mode": "dataset_batches",
        }

    def _build_query_progress_payload(
        self,
        *,
        current_queries: int,
        total_queries: int,
        batch_size: int,
    ) -> dict[str, Any]:
        context = self._require_context()
        safe_total = max(int(total_queries), 1)
        safe_queries = min(max(int(current_queries), 0), safe_total)
        current_batch = max(int(context.metadata.get("_current_batch_index", 1)), 1)
        total_batches = max(int(context.metadata.get("_total_batches", 1)), 1)
        completed_images = max(int(context.metadata.get("_completed_images", 0)), 0)
        target_image_count = max(int(context.metadata.get("_target_image_count", batch_size)), 0)
        ratio = (((current_batch - 1) * safe_total) + safe_queries) / (total_batches * safe_total)
        return {
            "current_batch": current_batch,
            "total_batches": total_batches,
            "current_step": safe_queries,
            "total_steps": safe_total,
            "current_query": safe_queries,
            "total_queries": safe_total,
            "batch_size": max(int(batch_size), 1),
            "parallel_image_count": max(int(batch_size), 1),
            "completed_images": completed_images,
            "target_image_count": target_image_count,
            "progress_percent": round(ratio * 100.0, 2),
            "mode": "queries",
        }

    def _raise_if_cancelled(self) -> None:
        context = self._require_context()
        cancel_event = context.metadata.get("_cancel_event")
        if cancel_event is None or not getattr(cancel_event, "is_set", lambda: False)():
            return
        progress = context.metadata.get("_progress")
        details: dict[str, Any] = {}
        if isinstance(progress, dict):
            details["progress"] = progress
        raise TaskCancelledError("任务已取消。", details=details)

    @abstractmethod
    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        """Generate adversarial examples for a single batch."""


class GradientAttack(BaseAttack):
    """Common base class for gradient-based white-box attacks."""
