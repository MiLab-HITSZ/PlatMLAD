"""Synchronous execution engine for attack runs over one or more batches."""

from __future__ import annotations

import copy
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch

from adv_lib.core.constants import (
    DEFAULT_AUGMENTATION_LABEL_INDEX,
    DEFAULT_REDUCTION_LABEL_INDEX,
    TARGETED,
    TARGET_STRATEGY_EXTREME_FLIP,
    TARGET_STRATEGY_HIDE_ALL,
    TARGET_STRATEGY_HIDE_SINGLE,
    TARGET_STRATEGY_LABEL_AUGMENTATION,
    TARGET_STRATEGY_LABEL_REDUCTION,
    TARGET_STRATEGY_RANDOM_FLIP,
    TARGET_STRATEGY_SHOW_ALL,
    TARGET_STRATEGY_SINGLE_ADD_RANDOM,
    TARGET_STRATEGY_SINGLE_HIDE_RANDOM,
)
from adv_lib.core.exceptions import ProviderError, TaskCancelledError, ValidationError
from adv_lib.engine.context import AttackContext
from adv_lib.engine.evaluator import BaseSuccessEvaluator, ThresholdSuccessEvaluator
from adv_lib.engine.reporter import BaseReporter, CallbackReporter, MemoryReporter, encode_image_tensor
from adv_lib.library import attacks as _registered_attacks  # noqa: F401
from adv_lib.library.attacks.registry import create_attack
from adv_lib.library.providers.base_dataset_provider import BaseDatasetProvider
from adv_lib.library.providers.base_model_provider import BaseModelProvider
from adv_lib.library.utils.losses import get_default_loss_fn
from adv_lib.library.utils.metrics import compute_perturbation_norms
from adv_lib.library.utils.seed import set_seed
from adv_lib.schemas.attack_request import AttackRequest
from adv_lib.schemas.attack_result import AttackResult


class AttackEngine:
    """Core orchestrator that decouples providers from attack implementations."""

    def __init__(
        self,
        *,
        model_provider: BaseModelProvider,
        dataset_provider: BaseDatasetProvider,
        reporter: BaseReporter | None = None,
        success_evaluator: BaseSuccessEvaluator | None = None,
    ) -> None:
        self.model_provider = model_provider
        self.dataset_provider = dataset_provider
        self.reporter = reporter or MemoryReporter()
        self.success_evaluator = success_evaluator or ThresholdSuccessEvaluator()

    def run(self, request: AttackRequest) -> AttackResult:
        """Run one attack request synchronously and return a structured result."""

        request.validate()
        if request.seed is not None:
            set_seed(request.seed)

        self.reporter.reset()
        self.reporter.log(f"开始执行攻击：{request.attack_name}，模式：{request.attack_mode}。")

        model_bundle = self.model_provider.get_model_bundle(request=request)
        model = model_bundle.model
        if not isinstance(model, torch.nn.Module):
            raise ProviderError("model_provider.get_model_bundle() 必须返回一个 torch.nn.Module 实例。")
        for key, value in model_bundle.metadata.items():
            self.reporter.set_metric(key, value)

        device = self._resolve_device(request.device)
        model = model.to(device)
        model.eval()

        batches, total_batches, selected_image_count, dataset_size = self._resolve_batches(request=request)
        total_steps = self._resolve_total_steps(request)
        require_clean_correct = bool(request.extra_params.get("require_clean_correct", False))
        skipped_misclassified = 0
        uses_query_progress = getattr(create_attack(request.attack_name), "progress_mode", "steps") == "queries"

        aggregated_loss_sums: dict[int, float] = defaultdict(float)
        aggregated_loss_counts: dict[int, int] = defaultdict(int)
        aggregated_perturbation_sums: dict[int, float] = defaultdict(float)
        aggregated_perturbation_counts: dict[int, int] = defaultdict(int)
        aggregated_step_success_weighted: dict[int, float] = defaultdict(float)
        aggregated_step_success_examples: dict[int, int] = defaultdict(int)

        processed_images = 0
        processed_batches = 0
        cumulative_successes = 0
        all_linf: list[float] = []
        all_l2: list[float] = []
        all_l1: list[float] = []
        all_l0: list[float] = []
        all_rmsd: list[float] = []
        successful_perturbation_sums = {
            "linf": 0.0,
            "l2": 0.0,
            "l1": 0.0,
            "l0": 0.0,
            "rmsd": 0.0,
        }
        successful_perturbation_count = 0
        query_count_sum = 0.0
        query_count_total = 0
        batch_previews: list[dict[str, Any]] = []

        preview_clean_examples: torch.Tensor | None = None
        preview_adv_examples: torch.Tensor | None = None
        preview_labels: torch.Tensor | None = None
        preview_adv_labels: torch.Tensor | None = None
        preview_intermediate_records: list[dict[str, Any]] = []

        overall_start = time.perf_counter()

        for batch_index, raw_batch in enumerate(batches, start=1):
            if processed_images >= selected_image_count:
                break
            batch = self._move_batch_to_device(raw_batch, device)
            inputs, labels = self._validate_and_extract_batch(batch=batch)
            batch["labels"] = labels

            if require_clean_correct:
                # 仅攻击模型当前参数下能正确分类的样本（预测与真实标签完全一致），
                # 不足目标样本数时继续从后续批次补充。
                with torch.no_grad():
                    pre_logits = model(inputs)
                clean_pred = (torch.sigmoid(pre_logits) >= request.threshold).to(dtype=labels.dtype)
                correct_mask = clean_pred.eq(labels).all(dim=1)
                skipped_misclassified += int((~correct_mask).sum().item())
                if not bool(correct_mask.any()):
                    continue
                remaining = selected_image_count - processed_images
                keep_indices = torch.nonzero(correct_mask, as_tuple=False).flatten()[:remaining]
                batch = self._index_batch(batch, keep_indices)
                inputs, labels = self._validate_and_extract_batch(batch=batch)
                batch["labels"] = labels

            batch = self._apply_target_strategy(batch=batch, request=request)

            batch_size = int(inputs.shape[0])
            attack = create_attack(request.attack_name)
            batch_progress = self._build_progress_payload(
                batch_index=batch_index,
                total_batches=total_batches,
                current_step=0,
                total_steps=total_steps,
                batch_size=batch_size,
                completed_images=processed_images,
                target_image_count=selected_image_count,
            )
            if getattr(attack, "progress_mode", "steps") == "queries":
                batch_progress = self._build_query_progress_payload(
                    batch_index=batch_index,
                    total_batches=total_batches,
                    current_queries=0,
                    total_queries=int(request.extra_params.get("max_queries", 3000)) * max(batch_size, 1),
                    batch_size=batch_size,
                    completed_images=processed_images,
                    target_image_count=selected_image_count,
                )
            evaluator = self._build_success_evaluator(request)
            context = AttackContext(
                request=request,
                device=device,
                evaluator=evaluator,
                loss_fn=request.extra_params.get("loss_fn", get_default_loss_fn()),
                input_bounds=request.clip_bounds,
                metadata={
                    "model_provider": type(self.model_provider).__name__,
                    "_cancel_event": request.extra_params.get("cancel_event"),
                    "_current_batch_index": batch_index,
                    "_total_batches": total_batches,
                    "_target_image_count": selected_image_count,
                    "_completed_images": processed_images,
                    "_progress": batch_progress,
                    **model_bundle.metadata,
                },
            )

            attack.setup(context)
            attack.validate_params(request)
            self._raise_if_cancelled(context)

            self.reporter.report_step(
                step=0,
                loss=None,
                perturbation=None,
                success_rate=None,
                extra={
                    "progress": batch_progress,
                    "current_batch": batch_index,
                    "total_batches": total_batches,
                    "processed_batches_for_step": 0,
                },
            )

            with torch.no_grad():
                clean_logits = model(inputs)
            context.metadata["_clean_logits"] = clean_logits.detach()

            def handle_step(
                step: int,
                loss: float | None,
                perturbation: float | None,
                success_rate: float | None,
                extra: dict[str, Any] | None,
            ) -> None:
                incoming_progress = extra.get("progress") if isinstance(extra, dict) else None
                is_query_progress = isinstance(incoming_progress, dict) and incoming_progress.get("mode") == "queries"
                if is_query_progress:
                    progress = {
                        **incoming_progress,
                        "current_batch": batch_index,
                        "total_batches": total_batches,
                        "batch_size": batch_size,
                        "parallel_image_count": batch_size,
                        "completed_images": processed_images,
                        "target_image_count": selected_image_count,
                    }
                else:
                    progress = self._build_progress_payload(
                        batch_index=batch_index,
                        total_batches=total_batches,
                        current_step=step,
                        total_steps=total_steps,
                        batch_size=batch_size,
                        completed_images=processed_images,
                        target_image_count=selected_image_count,
                    )
                averaged_loss = None
                averaged_perturbation = None
                averaged_step_success_rate = None

                if loss is not None:
                    aggregated_loss_sums[step] += float(loss)
                    aggregated_loss_counts[step] += 1
                    averaged_loss = (
                        float(loss)
                        if is_query_progress
                        else aggregated_loss_sums[step] / aggregated_loss_counts[step]
                    )
                if perturbation is not None:
                    aggregated_perturbation_sums[step] += float(perturbation)
                    aggregated_perturbation_counts[step] += 1
                    averaged_perturbation = (
                        float(perturbation)
                        if is_query_progress
                        else aggregated_perturbation_sums[step] / aggregated_perturbation_counts[step]
                    )
                if success_rate is not None:
                    aggregated_step_success_weighted[step] += float(success_rate) * batch_size
                    aggregated_step_success_examples[step] += batch_size
                    averaged_step_success_rate = (
                        aggregated_step_success_weighted[step] / aggregated_step_success_examples[step]
                    )

                self.reporter.report_step(
                    step=step,
                    loss=averaged_loss,
                    perturbation=averaged_perturbation,
                    success_rate=averaged_step_success_rate,
                    extra={
                        "progress": progress,
                        "current_batch": batch_index,
                        "total_batches": total_batches,
                        "processed_batches_for_step": 1 if is_query_progress else aggregated_loss_counts.get(step, 0),
                    },
                )

            def handle_image(name: str, image: torch.Tensor, step: int | None) -> None:
                del name, image, step

            batch_reporter = CallbackReporter(on_step=handle_step, on_image=handle_image)
            artifacts = attack.run(batch=batch, model=model, reporter=batch_reporter)
            self._raise_if_cancelled(context)
            batch_query_counts = self._extract_query_counts(
                artifacts.metadata,
                max_queries=int(request.extra_params.get("max_queries") or 0),
            )
            if batch_query_counts:
                query_count_sum += sum(batch_query_counts)
                query_count_total += len(batch_query_counts)
                self.reporter.log_metric(
                    "queries_mean",
                    query_count_sum / query_count_total,
                    step=batch_index,
                )

            adv_examples = artifacts.adv_examples.detach()
            with torch.no_grad():
                adv_logits = model(adv_examples)

            success_mask = evaluator.evaluate(
                clean_logits=clean_logits,
                adv_logits=adv_logits,
                labels=labels,
                request=request,
                batch=batch,
            )
            distance_success_mask = self._extract_bool_mask(
                artifacts.metadata,
                "distance_success_mask",
                batch_size=batch_size,
                device=success_mask.device,
            )
            if distance_success_mask is not None:
                success_mask = success_mask & distance_success_mask

            perturbation_norms = compute_perturbation_norms(inputs, adv_examples)
            # 成功判定的范数约束：可自选范数类型与阈值；默认无约束。
            # 兼容旧参数 max_l2_success（等价于 success_norm="L2"）。
            success_norm = str(request.extra_params.get("success_norm") or "").strip()
            success_threshold = request.extra_params.get("success_norm_threshold")
            if success_threshold in (None, ""):
                legacy_l2 = request.extra_params.get("max_l2_success")
                if legacy_l2 not in (None, ""):
                    success_norm = success_norm or "L2"
                    success_threshold = legacy_l2
            if success_norm and success_threshold not in (None, ""):
                norm_key_map = {"L_inf": "linf", "L2": "l2", "L1": "l1", "L0": "l0"}
                norm_key = norm_key_map.get(success_norm)
                if norm_key is None:
                    raise ValidationError(
                        f"成功判定约束不支持的范数类型：'{success_norm}'（可选 L_inf/L2/L1/L0）。"
                    )
                norm_values = torch.as_tensor(
                    [float(value) for value in perturbation_norms[norm_key]],
                    device=success_mask.device,
                )
                success_mask = success_mask & (norm_values <= float(success_threshold))
            batch_success_count = int(success_mask.sum().item())
            cumulative_successes += batch_success_count
            processed_images += batch_size
            processed_batches = batch_index

            all_linf.extend(float(value) for value in perturbation_norms["linf"])
            all_l2.extend(float(value) for value in perturbation_norms["l2"])
            all_l1.extend(float(value) for value in perturbation_norms["l1"])
            all_l0.extend(float(value) for value in perturbation_norms["l0"])
            all_rmsd.extend(float(value) for value in perturbation_norms["rmsd"])

            if batch_success_count > 0:
                successful_norms = compute_perturbation_norms(inputs[success_mask], adv_examples[success_mask])
                successful_perturbation_sums["linf"] += sum(float(value) for value in successful_norms["linf"])
                successful_perturbation_sums["l2"] += sum(float(value) for value in successful_norms["l2"])
                successful_perturbation_sums["l1"] += sum(float(value) for value in successful_norms["l1"])
                successful_perturbation_sums["l0"] += sum(float(value) for value in successful_norms["l0"])
                successful_perturbation_sums["rmsd"] += sum(float(value) for value in successful_norms["rmsd"])
                successful_perturbation_count += batch_success_count

                self.reporter.log_metric(
                    "linf_mean",
                    successful_perturbation_sums["linf"] / successful_perturbation_count,
                    step=batch_index,
                )
                self.reporter.log_metric(
                    "l2_mean",
                    successful_perturbation_sums["l2"] / successful_perturbation_count,
                    step=batch_index,
                )
                self.reporter.log_metric(
                    "l1_mean",
                    successful_perturbation_sums["l1"] / successful_perturbation_count,
                    step=batch_index,
                )
                self.reporter.log_metric(
                    "l0_mean",
                    successful_perturbation_sums["l0"] / successful_perturbation_count,
                    step=batch_index,
                )
                self.reporter.log_metric(
                    "rmsd_mean",
                    successful_perturbation_sums["rmsd"] / successful_perturbation_count,
                    step=batch_index,
                )
            adv_labels = evaluator.binarize(adv_logits)

            batch_preview = self._build_batch_preview(
                batch=batch,
                batch_index=batch_index,
                inputs=inputs,
                adv_examples=adv_examples,
                success_mask=success_mask,
            )
            batch_previews.append(batch_preview)
            self.reporter.log_metric("batch_preview", batch_preview, step=batch_index)

            if preview_clean_examples is None:
                preview_clean_examples = inputs.detach().cpu()
                preview_adv_examples = adv_examples.detach().cpu()
                preview_labels = labels.detach().cpu()
                preview_adv_labels = adv_labels.detach().cpu()

            global_success_rate = cumulative_successes / processed_images
            self.reporter.log_metric("global_success_rate", global_success_rate, step=batch_index)
            if all_l2:
                self.reporter.log_metric(
                    "global_l2_mean",
                    sum(all_l2) / len(all_l2),
                    step=batch_index,
                )
            self.reporter.log_metric("processed_image_count", processed_images, step=batch_index)
            self.reporter.log_metric("processed_batch_count", processed_batches, step=batch_index)
            self.reporter.log_metric("selected_image_count", selected_image_count, step=batch_index)

        total_elapsed = time.perf_counter() - overall_start
        if preview_clean_examples is None:
            raise ProviderError("未能从数据集中加载任何 batch。")

        if uses_query_progress:
            aggregated_losses = [
                aggregated_loss_sums[step] / aggregated_loss_counts[step]
                for step in sorted(aggregated_loss_counts)
                if aggregated_loss_counts.get(step, 0) > 0
            ]
        else:
            aggregated_losses = [
                aggregated_loss_sums[step] / aggregated_loss_counts[step]
                for step in range(1, total_steps + 1)
                if aggregated_loss_counts.get(step, 0) > 0
            ]
        linf_mean = (
            successful_perturbation_sums["linf"] / successful_perturbation_count
            if successful_perturbation_count
            else None
        )
        l2_mean = (
            successful_perturbation_sums["l2"] / successful_perturbation_count
            if successful_perturbation_count
            else None
        )
        l1_mean = (
            successful_perturbation_sums["l1"] / successful_perturbation_count
            if successful_perturbation_count
            else None
        )
        l0_mean = (
            successful_perturbation_sums["l0"] / successful_perturbation_count
            if successful_perturbation_count
            else None
        )
        rmsd_mean = (
            successful_perturbation_sums["rmsd"] / successful_perturbation_count
            if successful_perturbation_count
            else None
        )
        overall_success_rate = cumulative_successes / processed_images if processed_images else 0.0
        queries_mean = query_count_sum / query_count_total if query_count_total else None

        self.reporter.set_metric("success_rate", overall_success_rate)
        self.reporter.set_metric("time_cost", total_elapsed)
        max_l2_success_final = request.extra_params.get("max_l2_success")
        success_norm_final = str(request.extra_params.get("success_norm") or "").strip()
        success_threshold_final = request.extra_params.get("success_norm_threshold")
        if success_threshold_final in (None, "") and max_l2_success_final not in (None, ""):
            success_norm_final = success_norm_final or "L2"
            success_threshold_final = max_l2_success_final
        if success_norm_final and success_threshold_final not in (None, ""):
            self.reporter.set_metric("success_norm_threshold", float(success_threshold_final))
            self.reporter.set_metric("success_norm_name", success_norm_final)
        if linf_mean is not None:
            self.reporter.set_metric("linf_mean", linf_mean)
            self.reporter.set_metric("l2_mean", l2_mean)
            self.reporter.set_metric("l1_mean", l1_mean)
            self.reporter.set_metric("l0_mean", l0_mean)
            self.reporter.set_metric("rmsd_mean", rmsd_mean)
        self.reporter.set_metric("processed_image_count", processed_images)
        self.reporter.set_metric("processed_batch_count", processed_batches)
        self.reporter.set_metric("selected_image_count", selected_image_count)
        if require_clean_correct:
            self.reporter.set_metric("skipped_misclassified", skipped_misclassified)
        self.reporter.set_metric("dataset_size", dataset_size)
        if queries_mean is not None:
            self.reporter.set_metric("queries_mean", queries_mean)

        return AttackResult(
            attack_name=request.attack_name,
            attack_mode=request.attack_mode,
            success_rate=overall_success_rate,
            clean_examples=preview_clean_examples,
            adv_examples=preview_adv_examples if preview_adv_examples is not None else preview_clean_examples,
            labels=preview_labels if preview_labels is not None else torch.empty(0),
            adv_labels=preview_adv_labels if preview_adv_labels is not None else torch.empty(0),
            losses=aggregated_losses,
            perturbation_norms={
                "linf": all_linf,
                "l2": all_l2,
                "l1": all_l1,
                "l0": all_l0,
                "rmsd": all_rmsd,
                "linf_mean": linf_mean,
                "l2_mean": l2_mean,
                "l1_mean": l1_mean,
                "l0_mean": l0_mean,
                "rmsd_mean": rmsd_mean,
            },
            time_cost=total_elapsed,
            intermediate_records=preview_intermediate_records,
            batch_previews=batch_previews,
            logs=list(self.reporter.logs),
            metrics=dict(self.reporter.metrics),
            successful_image_count=cumulative_successes,
            processed_image_count=processed_images,
            processed_batch_count=processed_batches,
            total_batch_count=total_batches,
            dataset_size=dataset_size,
        )

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        normalized = str(device_name).strip().lower()
        if normalized.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(device_name)

    @staticmethod
    def _resolve_total_steps(request: AttackRequest) -> int:
        attack_name = request.attack_name.lower()
        if attack_name == "fgsm":
            return 1
        if attack_name in {"ml_cw", "ml_rank1", "ml_rank2"}:
            return max(int(request.extra_params.get("binary_search_steps", 10)), 1)
        if attack_name == "ml_jsma":
            return max(int(request.extra_params.get("gamma", 10)), 1)
        return max(int(request.max_iters), 1)

    @staticmethod
    def _extract_query_counts(metadata: dict[str, Any], max_queries: int = 0) -> list[int]:
        raw_counts = metadata.get("queries") if isinstance(metadata, dict) else None
        if not isinstance(raw_counts, Iterable) or isinstance(raw_counts, (str, bytes, dict)):
            return []
        query_counts: list[int] = []
        for raw_value in raw_counts:
            try:
                value = int(raw_value)
            except (TypeError, ValueError):
                continue
            if value < 0:
                continue
            # 硬封顶：返回的查询次数不得超过任务设定的查询预算。
            if max_queries > 0:
                value = min(value, max_queries)
            query_counts.append(value)
        return query_counts

    @staticmethod
    def _extract_bool_mask(
        metadata: dict[str, Any],
        name: str,
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        raw_mask = metadata.get(name) if isinstance(metadata, dict) else None
        if raw_mask is None:
            return None
        if isinstance(raw_mask, torch.Tensor):
            mask = raw_mask.detach().to(device=device, dtype=torch.bool).flatten()
        elif isinstance(raw_mask, Iterable) and not isinstance(raw_mask, (str, bytes, dict)):
            mask = torch.as_tensor(list(raw_mask), device=device, dtype=torch.bool).flatten()
        else:
            return None
        if int(mask.numel()) != int(batch_size):
            return None
        return mask

    @staticmethod
    def _build_progress_payload(
        *,
        batch_index: int,
        total_batches: int,
        current_step: int,
        total_steps: int,
        batch_size: int,
        completed_images: int,
        target_image_count: int,
    ) -> dict[str, Any]:
        safe_total_batches = max(int(total_batches), 1)
        safe_total_steps = max(int(total_steps), 1)
        safe_batch_index = min(max(int(batch_index), 1), safe_total_batches)
        safe_step = min(max(int(current_step), 0), safe_total_steps)
        # 按已攻击样本数（含当前批次内步进）计算百分比：凑满目标样本即结束，
        # 避免用整个数据集批数作分母导致中途进度失真、完成时突跳 100%。
        safe_target = max(int(target_image_count), 1)
        safe_batch_size = max(int(batch_size), 1)
        images_done = max(int(completed_images), 0) + safe_batch_size * (safe_step / safe_total_steps)
        progress_percent = round(min(images_done / safe_target, 1.0) * 100.0, 2)
        return {
            "current_batch": safe_batch_index,
            "total_batches": safe_total_batches,
            "current_step": safe_step,
            "total_steps": safe_total_steps,
            "batch_size": safe_batch_size,
            "parallel_image_count": safe_batch_size,
            "completed_images": max(int(completed_images), 0),
            "target_image_count": max(int(target_image_count), 0),
            "progress_percent": progress_percent,
            "mode": "dataset_batches",
        }

    @staticmethod
    def _build_query_progress_payload(
        *,
        batch_index: int,
        total_batches: int,
        current_queries: int,
        total_queries: int,
        batch_size: int,
        completed_images: int,
        target_image_count: int,
    ) -> dict[str, Any]:
        safe_total_batches = max(int(total_batches), 1)
        safe_total_queries = max(int(total_queries), 1)
        safe_batch_index = min(max(int(batch_index), 1), safe_total_batches)
        safe_queries = min(max(int(current_queries), 0), safe_total_queries)
        safe_target = max(int(target_image_count), 1)
        safe_batch_size = max(int(batch_size), 1)
        images_done = max(int(completed_images), 0) + safe_batch_size * (safe_queries / safe_total_queries)
        progress_percent = round(min(images_done / safe_target, 1.0) * 100.0, 2)
        return {
            "current_batch": safe_batch_index,
            "total_batches": safe_total_batches,
            "current_step": safe_queries,
            "total_steps": safe_total_queries,
            "current_query": safe_queries,
            "total_queries": safe_total_queries,
            "batch_size": safe_batch_size,
            "parallel_image_count": safe_batch_size,
            "completed_images": max(int(completed_images), 0),
            "target_image_count": max(int(target_image_count), 0),
            "progress_percent": progress_percent,
            "mode": "queries",
        }

    @staticmethod
    def _raise_if_cancelled(context: AttackContext) -> None:
        cancel_event = context.metadata.get("_cancel_event")
        if cancel_event is None or not getattr(cancel_event, "is_set", lambda: False)():
            return
        progress = context.metadata.get("_progress")
        details: dict[str, Any] = {}
        if isinstance(progress, dict):
            details["progress"] = progress
        raise TaskCancelledError("任务已取消。", details=details)

    def _resolve_batches(
        self,
        *,
        request: AttackRequest,
    ) -> tuple[Iterable[dict[str, Any]], int, int, int]:
        batch_size = int(request.extra_params.get("batch_size", 1))
        try:
            dataloader = self.dataset_provider.get_dataloader(
                dataset_name=request.dataset_name or "",
                batch_size=batch_size,
                request=request,
            )
            total_batches = len(dataloader)
            selected_image_count = int(request.extra_params.get("_resolved_sample_count", batch_size * total_batches))
            dataset_size = int(request.extra_params.get("_resolved_dataset_size", selected_image_count))
            return dataloader, total_batches, selected_image_count, dataset_size
        except (NotImplementedError, AttributeError, TypeError):
            batch = self.dataset_provider.get_batch(request=request)
            if not isinstance(batch, dict):
                raise ProviderError("dataset_provider.get_batch() 必须返回字典类型的 batch。")
            inputs = batch.get("inputs")
            if not isinstance(inputs, torch.Tensor):
                raise ProviderError("batch 中必须包含 'inputs' 张量。")
            selected_image_count = int(inputs.shape[0])
            return [batch], 1, selected_image_count, selected_image_count

    @staticmethod
    def _index_batch(batch: dict[str, Any], indices: torch.Tensor) -> dict[str, Any]:
        """按索引选择 batch 中的样本（张量按第 0 维选择，列表按位置选择）。"""

        selected: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] >= int(indices.max().item()) + 1:
                selected[key] = value.index_select(0, indices.to(value.device))
            elif isinstance(value, (list, tuple)):
                selected[key] = [value[int(i)] for i in indices.tolist()]
            else:
                selected[key] = value
        return selected

    @staticmethod
    def _extract_sample_path(batch: dict[str, Any], sample_index: int) -> str | None:
        raw_paths = batch.get("paths")
        if not isinstance(raw_paths, (list, tuple)):
            return None
        if sample_index < 0 or sample_index >= len(raw_paths):
            return None
        path_value = raw_paths[sample_index]
        if path_value is None:
            return None
        return str(path_value)

    def _build_batch_preview(
        self,
        *,
        batch: dict[str, Any],
        batch_index: int,
        inputs: torch.Tensor,
        adv_examples: torch.Tensor,
        success_mask: torch.Tensor,
    ) -> dict[str, Any]:
        success_indices = success_mask.nonzero(as_tuple=False).flatten()
        batch_size = int(inputs.shape[0])
        success_count = int(success_mask.sum().item())
        preview: dict[str, Any] = {
            "batch_index": batch_index,
            "batch_size": batch_size,
            "success_count": success_count,
            "has_success": success_count > 0,
        }
        if success_count <= 0:
            preview["message"] = "无攻击成功的样本"
            # 即便没有成功样本，也带上该批次"代表性"的原图（取首张），
            # 让前端可以展示"该批次处理了哪些图，但都没攻成功"。
            if batch_size > 0:
                fallback_index = 0
                preview["sample_index"] = fallback_index
                preview["path"] = self._extract_sample_path(batch, fallback_index)
                preview["clean_image_base64"] = encode_image_tensor(inputs[fallback_index])
            return preview

        sample_index = int(success_indices[0].item())
        preview["sample_index"] = sample_index
        preview["path"] = self._extract_sample_path(batch, sample_index)
        preview["clean_image_base64"] = encode_image_tensor(inputs[sample_index])
        preview["adv_image_base64"] = encode_image_tensor(adv_examples[sample_index])
        return preview

    def _build_success_evaluator(self, request: AttackRequest) -> BaseSuccessEvaluator:
        evaluator = copy.copy(self.success_evaluator)
        if hasattr(evaluator, "threshold"):
            evaluator.threshold = request.threshold
        return evaluator

    def _apply_target_strategy(
        self,
        *,
        batch: dict[str, Any],
        request: AttackRequest,
    ) -> dict[str, Any]:
        if request.attack_mode != TARGETED:
            return batch

        raw_strategy = request.extra_params.get("target_strategy")
        strategy = str(raw_strategy).strip() if raw_strategy is not None else ""
        if not strategy:
            if batch.get("target_labels") is None:
                raise ValidationError("目标攻击需要提供 target_strategy，或在 batch 中提供 target_labels。")
            return batch

        labels = batch["labels"]
        if strategy == TARGET_STRATEGY_HIDE_ALL:
            batch["target_labels"] = torch.zeros_like(labels, dtype=torch.float32, device=labels.device)
            return batch
        if strategy == TARGET_STRATEGY_SHOW_ALL:
            batch["target_labels"] = torch.ones_like(labels, dtype=torch.float32, device=labels.device)
            return batch
        if strategy in {TARGET_STRATEGY_HIDE_SINGLE, TARGET_STRATEGY_SINGLE_HIDE_RANDOM}:
            batch["target_labels"] = self._build_hide_single_targets(labels=labels, request=request)
            return batch
        if strategy == TARGET_STRATEGY_RANDOM_FLIP:
            batch["target_labels"] = self._build_random_flip_targets(labels=labels, request=request)
            return batch
        if strategy == TARGET_STRATEGY_EXTREME_FLIP:
            batch["target_labels"] = (1.0 - labels).to(dtype=torch.float32)
            return batch
        if strategy == TARGET_STRATEGY_LABEL_REDUCTION:
            batch["target_labels"] = self._build_fixed_label_targets(
                labels=labels,
                request=request,
                default_index=DEFAULT_REDUCTION_LABEL_INDEX,
                hide=True,
            )
            return batch
        if strategy == TARGET_STRATEGY_LABEL_AUGMENTATION:
            batch["target_labels"] = self._build_fixed_label_targets(
                labels=labels,
                request=request,
                default_index=DEFAULT_AUGMENTATION_LABEL_INDEX,
                hide=False,
            )
            return batch
        if strategy == TARGET_STRATEGY_SINGLE_ADD_RANDOM:
            raise ValidationError(f"目标攻击策略 '{strategy}' 暂未实现。")
        raise ValidationError(f"不支持的目标攻击策略：'{strategy}'。")

    @staticmethod
    def _strategy_generator(request: AttackRequest, *, batch_offset: int = 0) -> torch.Generator | None:
        if request.seed is None:
            return None
        return torch.Generator().manual_seed(int(request.seed) + batch_offset)

    def _build_hide_single_targets(
        self,
        *,
        labels: torch.Tensor,
        request: AttackRequest,
    ) -> torch.Tensor:
        """隐藏单标签：随机隐藏一个正标签（要求样本至少包含两个正标签）。"""

        target = labels.clone().to(dtype=torch.float32)
        generator = self._strategy_generator(request)
        for index in range(target.shape[0]):
            positives = torch.nonzero(labels[index] > 0.5, as_tuple=False).flatten()
            if positives.numel() < 2:
                raise ValidationError(
                    "隐藏单标签攻击要求样本至少包含两个正标签，"
                    f"当前样本（批次内第 {index + 1} 张）只有 {int(positives.numel())} 个正标签。"
                )
            choice = int(torch.randint(positives.numel(), (1,), generator=generator).item())
            target[index, int(positives[choice].item())] = 0.0
        return target

    def _build_random_flip_targets(
        self,
        *,
        labels: torch.Tensor,
        request: AttackRequest,
    ) -> torch.Tensor:
        """随机翻转：随机将一个正标签置 0、一个负标签置 1。"""

        target = labels.clone().to(dtype=torch.float32)
        generator = self._strategy_generator(request)
        for index in range(target.shape[0]):
            positives = torch.nonzero(labels[index] > 0.5, as_tuple=False).flatten()
            negatives = torch.nonzero(labels[index] <= 0.5, as_tuple=False).flatten()
            if positives.numel() < 1 or negatives.numel() < 1:
                raise ValidationError(
                    "随机翻转攻击要求样本同时包含正标签和负标签，"
                    f"当前样本（批次内第 {index + 1} 张）不满足条件。"
                )
            pos_choice = int(torch.randint(positives.numel(), (1,), generator=generator).item())
            neg_choice = int(torch.randint(negatives.numel(), (1,), generator=generator).item())
            target[index, int(positives[pos_choice].item())] = 0.0
            target[index, int(negatives[neg_choice].item())] = 1.0
        return target

    def _build_fixed_label_targets(
        self,
        *,
        labels: torch.Tensor,
        request: AttackRequest,
        default_index: int,
        hide: bool,
    ) -> torch.Tensor:
        """类别减少/增加：对所有样本隐藏/增强同一个预先指定的标签。"""

        num_classes = int(labels.shape[1])
        raw_index = request.extra_params.get("target_label_index")
        label_index = default_index if raw_index in (None, "") else int(raw_index)
        if not 0 <= label_index < num_classes:
            raise ValidationError(
                f"指定的目标标签索引 {label_index} 超出范围（数据集共 {num_classes} 类）。"
            )
        column = labels[:, label_index]
        if hide and not bool((column > 0.5).all()):
            raise ValidationError(
                f"类别减少攻击要求所有样本本身包含指定标签 {label_index}，当前批次存在不含该标签的样本。"
            )
        if not hide and not bool((column <= 0.5).all()):
            raise ValidationError(
                f"类别增加攻击要求所有样本本身不包含指定标签 {label_index}，当前批次存在已含该标签的样本。"
            )
        target = labels.clone().to(dtype=torch.float32)
        target[:, label_index] = 0.0 if hide else 1.0
        return target

    @staticmethod
    def _move_batch_to_device(
        batch: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(device)
                continue
            if isinstance(value, (str, bytes, bytearray)):
                moved[key] = value
                continue
            if isinstance(value, dict):
                moved[key] = value
                continue
            if isinstance(value, (list, tuple)) and any(
                isinstance(item, (str, bytes, bytearray, dict)) for item in value
            ):
                moved[key] = value
                continue
            try:
                moved[key] = torch.as_tensor(value, device=device)
            except (TypeError, ValueError):
                moved[key] = value
        return moved

    @staticmethod
    def _validate_and_extract_batch(
        *,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(batch, dict):
            raise ProviderError("dataset_provider.get_batch() 必须返回字典类型的 batch。")
        if "inputs" not in batch or "labels" not in batch:
            raise ProviderError("batch 中必须包含 'inputs' 和 'labels' 张量。")

        inputs = batch["inputs"]
        labels = batch["labels"].float()
        if not isinstance(inputs, torch.Tensor):
            raise ProviderError("batch 中的 'inputs' 必须是张量。")
        if inputs.ndim < 2:
            raise ValidationError("batch 的 inputs 至少需要 2 个维度。")
        if labels.ndim != 2:
            raise ValidationError("batch 的 labels 必须是二维 multi-hot 张量。")
        return inputs, labels
