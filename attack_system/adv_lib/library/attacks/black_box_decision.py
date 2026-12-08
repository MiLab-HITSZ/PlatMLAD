"""Reference-equivalent decision-based black-box attacks."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch

from adv_lib.core.constants import BLACK_BOX_SETTING, L2, LINF, OPTIMIZATION, TARGETED
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.registry import register_attack
from adv_lib.library.attacks.yolo_init import (
    HIDE_SINGLE_DATASETS,
    resolve_initial_adversarial,
)
from adv_lib.library.datasets.voc_adapter import OBJECT_CATEGORIES
from adv_lib.schemas.attack_request import AttackRequest


def _validate_label_only_strategy(request: AttackRequest) -> None:
    """仅标签攻击的策略限制：hide_single 仅支持 VOC 数据集（YOLO 为 VOC 检测器）。"""

    strategy = str(request.extra_params.get("target_strategy") or "").strip()
    if strategy in {"hide_single", "single_hide_random"}:
        dataset = (request.dataset_name or "").strip().lower()
        if dataset not in HIDE_SINGLE_DATASETS:
            raise ValidationError(
                "仅标签攻击（BA/HSJA/QEBA/GeoDA/SurFree）在 COCO、NUS-WIDE 数据集上"
                "仅支持隐藏全部标签（hide_all），不支持隐藏单个标签。"
            )


class _ProbabilityModel(torch.nn.Module):
    """Expose system logits as probabilities expected by the reference algorithms."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(inputs))


def _int_param(request: AttackRequest, name: str, default: int, minimum: int = 1) -> int:
    raw_value = request.extra_params.get(name, default)
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须是整数。") from exc
    if value < minimum:
        raise ValidationError(f"{name} 必须大于或等于 {minimum}。")
    return value


def _float_param(request: AttackRequest, name: str, default: float, minimum: float = 0.0) -> float:
    raw_value = request.extra_params.get(name, default)
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须是数值。") from exc
    if value < minimum:
        raise ValidationError(f"{name} 必须大于或等于 {minimum}。")
    return value


def _resolve_early_stop_threshold(request: AttackRequest, name: str = "early_stop_threshold") -> float:
    raw_value = request.extra_params.get(name)
    if raw_value in (None, ""):
        raise ValidationError(f"{name} 必须提供，用于当前范数下的早停判定。")
    value = _float_param(request, name, 0.0, 0.0)
    if request.norm == LINF and value > 1.0:
        raise ValidationError(f"{name} 在 L_inf 范数下必须位于 [0, 1] 范围内。")
    return value


def _constraint_from_norm(norm: str) -> str:
    return "linf" if norm == LINF else "l2"


def _as_bool(value: Any) -> bool:
    return bool(np.asarray(value).all())


def _prediction_changed(prediction: np.ndarray, clean_label: np.ndarray) -> np.ndarray:
    return np.any(np.asarray(prediction) != np.asarray(clean_label), axis=1)


def _threshold_ge(outputs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (outputs >= threshold).to(dtype=torch.float32)


def _threshold_gt(outputs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (outputs > threshold).to(dtype=torch.float32)


def _raise_if_cancelled_from_params(params: dict[str, Any]) -> None:
    cancel_callback = params.get("cancel_callback")
    if cancel_callback is not None:
        cancel_callback()


class _QueryBudgetExhausted(Exception):
    """查询预算耗尽：终止当前样本的攻击过程并返回已获得的最好结果。"""


class ReferenceEquivalentBlackBoxAttack(BaseAttack):
    """Common adapter glue around reference-equivalent black-box logic."""

    category = OPTIMIZATION
    attack_setting = BLACK_BOX_SETTING
    progress_mode = "queries"
    supported_norms = [L2, LINF]

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm not in self.supported_norms:
            raise ValidationError(
                f"攻击算法 '{self.name}' 仅支持范数 {self.supported_norms}，当前收到 '{request.norm}'。"
            )
        if request.max_iters < 1:
            raise ValidationError("max_iters 必须大于或等于 1。")
        lower, upper = self._get_clip_bounds()
        if lower >= upper:
            raise ValidationError("clip_bounds 必须满足下界小于上界。")
        _int_param(request, "max_queries", 3000, 1)

    def _probability_model(self, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        return _ProbabilityModel(model).to(device).eval()

    def _target_labels(
        self,
        *,
        batch: dict[str, torch.Tensor],
        clean_predictions: torch.Tensor,
    ) -> torch.Tensor | None:
        request = self._require_context().request
        if request.attack_mode != TARGETED:
            return None
        target_labels = batch.get("target_labels")
        if target_labels is None:
            raw_targets = request.extra_params.get("target_labels")
            if raw_targets is None:
                raise ValidationError("目标黑盒攻击需要提供 target_labels 或 target_strategy。")
            target_labels = torch.as_tensor(
                raw_targets,
                device=clean_predictions.device,
                dtype=clean_predictions.dtype,
            )
        return target_labels.to(device=clean_predictions.device, dtype=clean_predictions.dtype)

    def _predict_labels_ge(self, *, model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return _threshold_ge(model(inputs))

    def _predict_labels_gt(self, *, model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return _threshold_gt(model(inputs))

    def _target_numpy(
        self,
        *,
        target_labels: torch.Tensor | None,
        clean_predictions: torch.Tensor,
        sample_index: int,
        none_for_untargeted: bool,
    ) -> np.ndarray | None:
        if target_labels is not None:
            return target_labels[sample_index : sample_index + 1].detach().cpu().numpy()
        if none_for_untargeted:
            return None
        return torch.zeros_like(clean_predictions[sample_index : sample_index + 1]).detach().cpu().numpy()

    @staticmethod
    def _to_hwc_numpy(sample: torch.Tensor) -> np.ndarray:
        return sample.detach().cpu().permute(1, 2, 0).numpy()

    def _from_hwc_numpy(self, sample: np.ndarray, *, reference: torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(sample, device=reference.device, dtype=reference.dtype)
        if tensor.ndim == 3:
            tensor = tensor.permute(2, 0, 1)
        return self._clamp(tensor)

    def _distance_for_norm(self, original: torch.Tensor, adv_inputs: torch.Tensor, norm: str) -> torch.Tensor:
        diff = (adv_inputs - original).detach().flatten(1)
        if norm == LINF:
            return diff.abs().amax(dim=1)
        if norm == L2:
            return diff.norm(p=2, dim=1)
        return diff.norm(p=2, dim=1)

    def _configured_distance_threshold(self, request: AttackRequest) -> float | None:
        schema = getattr(self, "parameter_schema", {})
        if "early_stop_threshold" in schema and request.extra_params.get("early_stop_threshold") not in (None, ""):
            return _resolve_early_stop_threshold(request)
        if "l2_threshold" in schema and request.extra_params.get("l2_threshold") not in (None, ""):
            return _float_param(request, "l2_threshold", 0.0, 0.0)
        return None

    def _report_final(
        self,
        *,
        reporter: BaseReporter,
        original: torch.Tensor,
        adv_inputs: torch.Tensor,
        query_counts: list[int],
    ) -> list[float]:
        l2_distance = (adv_inputs - original).reshape(original.shape[0], -1).norm(p=2, dim=1).mean().item()
        losses = [float(l2_distance)]
        request = self._require_context().request
        schema_default = getattr(self, "parameter_schema", {}).get("max_queries", {}).get("default", 3000)
        max_queries = _int_param(request, "max_queries", int(schema_default), 1)
        batch_size = int(original.shape[0])
        current_queries = sum(query_counts) if query_counts else 0
        progress = self._build_progress_payload(
            current_step=max(int(request.max_iters), 1),
            total_steps=max(int(request.max_iters), 1),
            batch_size=int(original.shape[0]),
        )
        if self.progress_mode == "queries":
            progress = self._build_query_progress_payload(
                current_queries=current_queries,
                total_queries=max_queries * max(batch_size, 1),
                batch_size=batch_size,
            )
        self._require_context().metadata["_progress"] = progress
        report_step = current_queries if self.progress_mode == "queries" else max(int(request.max_iters), 1)
        reporter.report_step(
            step=report_step,
            loss=float(l2_distance),
            perturbation=float(l2_distance),
            success_rate=None,
            extra={
                "progress": progress,
                "queries_mean": sum(query_counts) / max(len(query_counts), 1),
                "queries_max": max(query_counts) if query_counts else 0,
            },
        )
        return losses


def _hsja_clip_image(image: np.ndarray, clip_min: float, clip_max: float) -> np.ndarray:
    return np.minimum(np.maximum(clip_min, image), clip_max)


def _hsja_compute_distance(x_ori: np.ndarray, x_pert: np.ndarray, constraint: str = "l2") -> float:
    if constraint == "l2":
        return float(np.linalg.norm(x_ori - x_pert))
    if constraint == "linf":
        return float(np.max(abs(x_ori - x_pert)))
    raise ValueError(f"Unknown constraint: {constraint}")


def _hsja_compute_l2_distance(x_ori: np.ndarray, x_pert: np.ndarray) -> float:
    return float(np.linalg.norm(x_ori - x_pert))


def _hsja_should_stop_for_distance(distance: float, threshold: float | None) -> bool:
    return threshold is not None and distance <= threshold


def _hsja_decision_function(
    *,
    model: torch.nn.Module,
    images: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    _raise_if_cancelled_from_params(params)
    images = _hsja_clip_image(images, params["clip_min"], params["clip_max"])
    query_counter = params.get("query_counter")
    max_queries = int(params.get("max_queries") or 0)
    if (
        query_counter is not None
        and max_queries > 0
        and query_counter[0] + int(images.shape[0]) > max_queries
    ):
        # 硬预算：本批查询会超出剩余预算时直接终止，返回已获得的最好结果。
        raise _QueryBudgetExhausted
    if query_counter is not None:
        query_counter[0] += int(images.shape[0])
    images_tensor = torch.tensor(np.transpose(images, (0, 3, 1, 2)), device=device).float()
    prob = np.asarray(((model(images_tensor) > 0.5) + 0).detach().cpu()).squeeze()
    _raise_if_cancelled_from_params(params)
    if params["target_label"] is None:
        clean_label = params.get("clean_label")
        if clean_label is not None:
            return _prediction_changed(prob, clean_label) + 0
        return np.all((prob == params["zero_label"]), axis=1) + 0
    return np.all((prob == params["target_label"]), axis=1) + 0


def _hsja_approximate_gradient(
    *,
    model: torch.nn.Module,
    sample: np.ndarray,
    num_evals: int,
    delta: float,
    params: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    _raise_if_cancelled_from_params(params)
    clip_max, clip_min = params["clip_max"], params["clip_min"]
    noise_shape = [num_evals] + list(params["shape"])
    if params["constraint"] == "l2":
        rv = np.random.randn(*noise_shape)
    elif params["constraint"] == "linf":
        rv = np.random.uniform(low=-1, high=1, size=noise_shape)
    else:
        raise ValueError(f"Unknown constraint: {params['constraint']}")

    rv = rv / np.sqrt(np.sum(rv**2, axis=(1, 2, 3), keepdims=True))
    perturbed = _hsja_clip_image(sample + delta * rv, clip_min, clip_max)
    rv = (perturbed - sample) / delta
    decisions = _hsja_decision_function(model=model, images=perturbed, params=params, device=device)
    _raise_if_cancelled_from_params(params)
    decision_shape = [len(decisions)] + [1] * len(params["shape"])
    fval = 2 * decisions.astype(float).reshape(decision_shape) - 1.0
    if np.mean(fval) == 1.0:
        gradf = np.mean(rv, axis=0)
    elif np.mean(fval) == -1.0:
        gradf = -np.mean(rv, axis=0)
    else:
        fval -= np.mean(fval)
        gradf = np.mean(fval * rv, axis=0)
    return gradf / np.linalg.norm(gradf)


def _hsja_project(original_image: np.ndarray, perturbed_images: np.ndarray, alphas: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    alphas_shape = [len(alphas)] + [1] * len(params["shape"])
    alphas = alphas.reshape(alphas_shape)
    if params["constraint"] == "l2":
        return (1 - alphas) * original_image + alphas * perturbed_images
    if params["constraint"] == "linf":
        return _hsja_clip_image(perturbed_images, original_image - alphas, original_image + alphas)
    raise ValueError(f"Unknown constraint: {params['constraint']}")


def _hsja_binary_search_batch(
    *,
    original_image: np.ndarray,
    perturbed_images: np.ndarray,
    model: torch.nn.Module,
    params: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, float, int, np.ndarray]:
    _raise_if_cancelled_from_params(params)
    dists_post_update = np.array(
        [_hsja_compute_distance(original_image, pert_img, params["constraint"]) for pert_img in perturbed_images]
    )
    if params["constraint"] == "linf":
        highs = dists_post_update
        thresholds = np.minimum(dists_post_update * params["theta"], params["theta"])
    else:
        highs = np.ones(len(perturbed_images))
        thresholds = params["theta"]
    lows = np.zeros(len(perturbed_images))
    num_queries = 0
    while np.max((highs - lows) / thresholds) > 1:
        _raise_if_cancelled_from_params(params)
        num_queries += 1
        mids = (highs + lows) / 2.0
        mid_images = _hsja_project(original_image, perturbed_images, mids, params)
        decisions = _hsja_decision_function(model=model, images=mid_images, params=params, device=device)
        lows = np.where(decisions == 0, mids, lows)
        highs = np.where(decisions == 1, mids, highs)

    out_images = _hsja_project(original_image, perturbed_images, highs, params)
    dists = np.array([_hsja_compute_distance(original_image, out_img, params["constraint"]) for out_img in out_images])
    idx = np.argmin(dists)
    dist = float(dists_post_update[idx])
    out_image = np.clip(out_images[idx], 0, 1)
    out_tensor = torch.tensor(np.transpose(out_image, (2, 0, 1)), device=device).unsqueeze(0).float()
    _raise_if_cancelled_from_params(params)
    prob = np.asarray(((model(out_tensor) > 0.5) + 0).detach().cpu())
    _raise_if_cancelled_from_params(params)
    if params["target_label"] is None:
        clean_label = params.get("clean_label")
        if clean_label is not None:
            is_adv = _prediction_changed(prob, clean_label)
        else:
            is_adv = np.all((prob == params["zero_label"]), axis=1)
    else:
        is_adv = np.all((prob == params["target_label"]), axis=1)
    return out_image, dist, num_queries, is_adv


def _hsja_initialize(
    *,
    model: torch.nn.Module,
    sample: np.ndarray,
    params: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, int, bool]:
    _raise_if_cancelled_from_params(params)
    num_evals = 0
    num_queries = 0
    if params["target_image"] is None:
        random_noise = np.random.uniform(params["clip_min"], params["clip_max"], size=params["shape"])
        while True:
            _raise_if_cancelled_from_params(params)
            num_queries += 1
            random_noise = np.random.uniform(params["clip_min"], params["clip_max"], size=params["shape"])
            blended_noise = 0.2 * sample + 0.8 * random_noise
            success = _hsja_decision_function(model=model, images=blended_noise[None], params=params, device=device)
            num_evals += 1
            if _as_bool(success):
                break
            if num_evals > 200:
                return sample.copy(), num_queries, False
            if num_evals >= 1e4:
                raise RuntimeError("Initialization failed! Use a misclassified image as target_image")

        low, high = 0.0, 1.0
        while high - low > 0.001:
            _raise_if_cancelled_from_params(params)
            num_queries += 1
            mid = (high + low) / 2.0
            blended = (1 - mid) * sample + mid * random_noise
            success = _hsja_decision_function(model=model, images=blended[None], params=params, device=device)
            if _as_bool(success):
                high = mid
            else:
                low = mid
        initialization = (1 - high) * sample + high * random_noise
    else:
        initialization = params["target_image"]
    return initialization, num_queries, True


def _hsja_geometric_progression_for_stepsize(
    *,
    x: np.ndarray,
    update: np.ndarray,
    dist: float,
    model: torch.nn.Module,
    params: dict[str, Any],
    device: torch.device,
) -> tuple[float, int]:
    _raise_if_cancelled_from_params(params)
    if not np.all(np.isfinite(update)):
        return 0.0, 0
    epsilon = dist / np.sqrt(params["cur_iter"])
    num_queries = 0

    def is_adversarial(eps: float) -> np.ndarray:
        new_x = x + eps * update
        return _hsja_decision_function(model=model, images=new_x[None], params=params, device=device)

    while not _as_bool(is_adversarial(epsilon)):
        _raise_if_cancelled_from_params(params)
        epsilon /= 2.0
        num_queries += 1
        query_counter = params.get("query_counter")
        if query_counter is not None and query_counter[0] >= params.get("max_queries", 0):
            return 0.0, num_queries
    return epsilon, num_queries


def _hsja_select_delta(params: dict[str, Any], dist_post_update: float) -> float:
    if params["cur_iter"] == 1:
        return 0.1 * (params["clip_max"] - params["clip_min"])
    if params["constraint"] == "l2":
        return float(np.sqrt(params["d"]) * params["theta"] * dist_post_update)
    if params["constraint"] == "linf":
        return float(params["d"] * params["theta"] * dist_post_update)
    raise ValueError(f"Unknown constraint: {params['constraint']}")


def _hsja_multilabel_adapted(
    *,
    model: torch.nn.Module,
    sample: np.ndarray,
    device: torch.device,
    clip_max: float = 1.0,
    clip_min: float = 0.0,
    constraint: str = "l2",
    num_iterations: int = 10,
    gamma: float = 1.0,
    target_label: np.ndarray | None = None,
    clean_label: np.ndarray | None = None,
    target_image: np.ndarray | None = None,
    stepsize_search: str = "geometric_progression",
    max_num_evals: int = 10000,
    init_num_evals: int = 100,
    max_queries: int = 3000,
    early_stop_threshold: float | None = None,
    cancel_callback: Callable[[], None] | None = None,
    progress_callback: Callable[[int, float | None], None] | None = None,
) -> tuple[np.ndarray, int]:
    sample_tensor = torch.tensor(np.transpose(sample, (2, 0, 1)), device=device).unsqueeze(0).float()
    model_output = model(sample_tensor)
    zero_label = np.asarray(((model_output > 0.5) + 0).detach().cpu()) * 0
    params = {
        "clip_max": clip_max,
        "clip_min": clip_min,
        "shape": sample.shape,
        "zero_label": zero_label,
        "clean_label": clean_label,
        "target_label": target_label,
        "target_image": target_image,
        "constraint": constraint,
        "num_iterations": num_iterations,
        "gamma": gamma,
        "d": int(np.prod(sample.shape)),
        "stepsize_search": stepsize_search,
        "max_num_evals": int(max_num_evals),
        "init_num_evals": init_num_evals,
        "max_queries": max_queries,
        "adv_save_dir": "",
        "image_idx": None,
        "cancel_callback": cancel_callback,
        "query_counter": [1],
    }
    if params["constraint"] == "l2":
        params["theta"] = params["gamma"] / (np.sqrt(params["d"]) * params["d"])
    else:
        params["theta"] = params["gamma"] / (params["d"] ** 2)

    def total_queries() -> int:
        return int(params["query_counter"][0])

    best_perturbed: np.ndarray | None = None
    best_dist = float("inf")

    def remember_adversarial(candidate: np.ndarray) -> float:
        nonlocal best_dist, best_perturbed
        candidate_dist = _hsja_compute_distance(candidate, sample, constraint)
        if candidate_dist <= best_dist:
            best_dist = candidate_dist
            best_perturbed = np.asarray(candidate).copy()
        return candidate_dist

    def best_or(candidate: np.ndarray) -> np.ndarray:
        return best_perturbed if best_perturbed is not None else candidate

    def report_progress(current: np.ndarray | None) -> None:
        if progress_callback is None:
            return
        distance = _hsja_compute_l2_distance(sample, current) if current is not None else None
        progress_callback(min(max(total_queries(), 0), int(params["max_queries"])), distance)

    try:
        perturbed, queries_init, init_found = _hsja_initialize(model=model, sample=sample, params=params, device=device)
    except _QueryBudgetExhausted:
        report_progress(None)
        return sample.copy(), min(total_queries(), int(params["max_queries"]))
    if not init_found:
        report_progress(None)
        return sample.copy(), total_queries()
    if total_queries() >= params["max_queries"]:
        result = best_or(perturbed)
        report_progress(result)
        return result, total_queries()

    try:
        perturbed, dist_post_update, queries_bs, is_adv = _hsja_binary_search_batch(
            original_image=sample,
            perturbed_images=np.expand_dims(perturbed, 0),
            model=model,
            params=params,
            device=device,
        )
    except _QueryBudgetExhausted:
        result = best_or(perturbed)
        report_progress(result)
        return result, min(total_queries(), int(params["max_queries"]))
    if not _as_bool(is_adv):
        result = best_or(perturbed)
        report_progress(result)
        return result, total_queries()

    dist = remember_adversarial(perturbed)
    report_progress(perturbed)
    if _hsja_should_stop_for_distance(best_dist, early_stop_threshold):
        return best_or(perturbed), total_queries()
    if total_queries() >= params["max_queries"]:
        return best_or(perturbed), total_queries()

    with torch.no_grad():
        for iteration in range(params["num_iterations"]):
            _raise_if_cancelled_from_params(params)
            if total_queries() >= params["max_queries"]:
                break
            params["cur_iter"] = iteration + 1
            delta = _hsja_select_delta(params, dist_post_update)
            num_evals = int(params["init_num_evals"] * np.sqrt(iteration + 1))
            num_evals = min(num_evals, params["max_num_evals"])
            try:
                gradf = _hsja_approximate_gradient(
                    model=model,
                    sample=perturbed,
                    num_evals=num_evals,
                    delta=delta,
                    params=params,
                    device=device,
                )
            except _QueryBudgetExhausted:
                break
            report_progress(perturbed)
            update = np.sign(gradf) if params["constraint"] == "linf" else gradf

            if params["stepsize_search"] == "geometric_progression":
                try:
                    epsilon, queries_step = _hsja_geometric_progression_for_stepsize(
                        x=perturbed,
                        update=update,
                        dist=dist,
                        model=model,
                        params=params,
                        device=device,
                    )
                    perturbed_new = _hsja_clip_image(perturbed + epsilon * update, clip_min, clip_max)
                    perturbed_new, dist_post_update, queries_bs, is_adv = _hsja_binary_search_batch(
                        original_image=sample,
                        perturbed_images=perturbed_new[None],
                        model=model,
                        params=params,
                        device=device,
                    )
                except _QueryBudgetExhausted:
                    break
                if not _as_bool(is_adv):
                    result = best_or(perturbed)
                    report_progress(result)
                    return result, total_queries()
                perturbed = perturbed_new
                report_progress(perturbed)

            dist = remember_adversarial(perturbed)
            if _hsja_should_stop_for_distance(best_dist, early_stop_threshold):
                return best_or(perturbed), total_queries()
            if total_queries() >= params["max_queries"]:
                break
    return best_or(perturbed), min(total_queries(), int(params["max_queries"]))


@register_attack("hsja")
class HSJAAttack(ReferenceEquivalentBlackBoxAttack):
    """HSJA with system adapters while preserving the reference update logic."""

    name = "hsja"
    supported_target_strategies = ["hide_single", "hide_all"]
    target_strategy_dataset_limits = {"hide_single": list(HIDE_SINGLE_DATASETS)}
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 3000, "min": 1},
        "early_stop_threshold": {"type": "float", "default": None, "min": 0, "nullable": True, "required": True},
        "init_num_evals": {"type": "int", "default": 100, "min": 1},
        "max_num_evals": {"type": "int", "default": 10000, "min": 1},
        "search_gamma": {"type": "float", "default": 1.0, "min": 0},
        "init_max_queries": {"type": "int", "default": 200, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _resolve_early_stop_threshold(request)
        _int_param(request, "init_num_evals", 100, 1)
        _int_param(request, "max_num_evals", 10000, 1)
        _float_param(request, "search_gamma", 1.0, 0.0)
        _int_param(request, "init_max_queries", 200, 1)
        _validate_label_only_strategy(request)

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        self._raise_if_cancelled()
        request = self._require_context().request
        original, _ = self._extract_inputs_and_labels(batch)
        probability_model = self._probability_model(model, original.device)
        clean_predictions = self._predict_labels_gt(model=probability_model, inputs=original)
        target_labels = self._target_labels(batch=batch, clean_predictions=clean_predictions)

        adv_inputs = original.detach().clone()
        query_counts: list[int] = []
        distance_success_mask: list[bool] = []
        distance_values: list[float] = []
        init_modes: list[str] = []
        init_query_counts: list[int] = []
        max_queries = _int_param(request, "max_queries", 3000, 1)
        init_query_budget = _int_param(request, "init_max_queries", 200, 1)
        early_stop_threshold = _resolve_early_stop_threshold(request)
        constraint = _constraint_from_norm(request.norm)
        batch_size = int(original.shape[0])
        batch_query_budget = max_queries * max(batch_size, 1)
        for sample_index in range(int(original.shape[0])):
            self._raise_if_cancelled()
            target = self._target_numpy(
                target_labels=target_labels,
                clean_predictions=clean_predictions,
                sample_index=sample_index,
                none_for_untargeted=True,
            )

            def report_query_progress(current_queries: int, current_l2: float | None = None) -> None:
                used_queries = sum(query_counts) + min(max(int(current_queries), 0), max_queries)
                progress = self._build_query_progress_payload(
                    current_queries=used_queries,
                    total_queries=batch_query_budget,
                    batch_size=batch_size,
                )
                self._require_context().metadata["_progress"] = progress
                reporter.report_step(
                    step=used_queries,
                    loss=current_l2,
                    perturbation=current_l2,
                    success_rate=None,
                    extra={"progress": progress},
                )

            init_adv, init_queries, init_mode = resolve_initial_adversarial(
                request=request,
                probability_model=probability_model,
                device=original.device,
                sample_chw=original[sample_index].detach().cpu().numpy(),
                target_bin=target,
                label_names=list(OBJECT_CATEGORIES),
                cancel_check=self._raise_if_cancelled,
                max_queries=init_query_budget,
            )
            init_modes.append(init_mode)
            init_query_counts.append(int(init_queries))
            if init_mode == "failed":
                distance_values.append(float("inf"))
                distance_success_mask.append(False)
                query_counts.append(0)  # 初始化查询不计入最终查询次数
                continue
            perturbed, queries = _hsja_multilabel_adapted(
                model=probability_model,
                sample=self._to_hwc_numpy(original[sample_index]),
                device=original.device,
                clip_max=float(request.clip_bounds[1]),
                clip_min=float(request.clip_bounds[0]),
                constraint=constraint,
                num_iterations=int(request.max_iters),
                gamma=_float_param(request, "search_gamma", 1.0, 0.0),
                target_label=target,
                clean_label=clean_predictions[sample_index : sample_index + 1].detach().cpu().numpy(),
                target_image=(
                    np.transpose(init_adv, (1, 2, 0)) if init_adv is not None else None
                ),
                max_num_evals=_int_param(request, "max_num_evals", 10000, 1),
                init_num_evals=_int_param(request, "init_num_evals", 100, 1),
                # 初始化查询（YOLO/随机扰动验证）不计入最终查询次数，
                # 攻击阶段独立使用完整查询预算。
                max_queries=max_queries,
                early_stop_threshold=early_stop_threshold,
                cancel_callback=self._raise_if_cancelled,
                progress_callback=report_query_progress,
            )
            adv_inputs[sample_index] = self._from_hwc_numpy(perturbed, reference=original[sample_index])
            distance = _hsja_compute_distance(self._to_hwc_numpy(original[sample_index]), perturbed, constraint)
            distance_values.append(float(distance))
            distance_success_mask.append(bool(distance <= early_stop_threshold))
            # 上报查询次数仅统计攻击阶段对受测模型的查询（初始化不计入）。
            query_counts.append(min(int(queries), max_queries))

        losses = self._report_final(
            reporter=reporter,
            original=original,
            adv_inputs=adv_inputs,
            query_counts=query_counts,
        )
        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "attack_setting": self.attack_setting,
                "reference": "black_adversarial_attack/hsja_multilabel.py",
                "queries": query_counts,
                "distance_values": distance_values,
                "distance_threshold": early_stop_threshold,
                "distance_success_mask": distance_success_mask,
                "init_modes": init_modes,
                "init_queries": init_query_counts,
                "adaptation": "device/io wrappers only; HSJA update logic preserved",
            },
        )


def _geoda_normalized_l2(values: torch.Tensor) -> torch.Tensor:
    return values / values.reshape(values.shape[0], -1).norm(p=2, dim=1).clamp_min(1e-12).view(
        -1, *([1] * (values.ndim - 1))
    )


def _geoda_dct_1d_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix with frequency index as row (n x n)."""
    k = np.arange(n, dtype=np.float64)
    matrix = np.cos(np.pi / n * (k[None, :] + 0.5) * k[:, None])
    matrix[0, :] *= np.sqrt(1.0 / n)
    matrix[1:, :] *= np.sqrt(2.0 / n)
    return matrix.astype(np.float32)


_GEODA_DCT_BASIS_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _geoda_dct_sub_basis(h: int, w: int, sub_dim: int) -> np.ndarray:
    """True 2-D DCT low-frequency sub-space basis, (h*w, sub_dim**2).

    Matches the original GeoDA basis (Rahmati et al. 2020): low-frequency
    atoms u, v in [0, sub_dim) built at the reference resolution 224 and
    nearest-neighbour upsampled to the target resolution (columns
    re-normalised to unit norm). Resolutions that are not integer multiples
    of 224 fall back to atoms built directly at (h, w).
    """
    key = (h, w, sub_dim)
    cached = _GEODA_DCT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    n0 = 224
    if h % n0 == 0 and w % n0 == 0 and sub_dim <= n0:
        matrix = _geoda_dct_1d_matrix(n0)[:sub_dim]
        basis0 = np.kron(matrix, matrix).T
        ry, rx = h // n0, w // n0
        if ry == 1 and rx == 1:
            basis = basis0.astype(np.float32)
        else:
            atoms = basis0.T.reshape(-1, n0, n0)
            atoms = np.repeat(np.repeat(atoms, ry, axis=1), rx, axis=2)
            basis = atoms.reshape(atoms.shape[0], -1).T
            norms = np.linalg.norm(basis, axis=0, keepdims=True)
            basis = (basis / np.clip(norms, 1e-12, None)).astype(np.float32)
    else:
        eff_dim = max(1, min(sub_dim, h, w))
        basis = np.kron(_geoda_dct_1d_matrix(h)[:eff_dim], _geoda_dct_1d_matrix(w)[:eff_dim]).T
        basis = basis.astype(np.float32)
    _GEODA_DCT_BASIS_CACHE[key] = basis
    return basis


class _GeoDAMultiLabelAdapted:
    """GeoDA reference logic with device-safe tensor operations."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        sub_dim: int = 75,
        grad_estimator_batch_size: int = 40,
        sigma: float = 0.0002,
        mu: float = 0.6,
        tol: float = 0.01,
        max_queries: int = 3000,
        distance_metric: str = "linf",
        verbose: bool = False,
        progress_callback: Callable[[int, float | None], None] | None = None,
        cancel_callback: Callable[[], None] | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.sub_dim = sub_dim
        self.batch_size = grad_estimator_batch_size
        self.sigma = sigma
        self.mu = mu
        self.tol = tol
        self.max_queries = max_queries
        self.distance_metric = distance_metric
        self.verbose = verbose
        self.progress_callback = progress_callback
        self.cancel_callback = cancel_callback
        self.query_count = 0
        self._last_reported_query = -1
        self._progress_interval = max(1, max_queries // 100)
        self.sub_basis: np.ndarray | None = None
        self.sub_basis_torch: torch.Tensor | None = None

    def _raise_if_cancelled(self) -> None:
        if self.cancel_callback is not None:
            self.cancel_callback()

    def _record_queries(self, count: int = 1, *, force: bool = False, distance: float | None = None) -> None:
        self.query_count += max(int(count), 0)
        if self.progress_callback is not None:
            capped_queries = min(self.query_count, self.max_queries)
            should_report = (
                force
                or capped_queries >= self.max_queries
                or capped_queries - self._last_reported_query >= self._progress_interval
            )
            if should_report:
                self._last_reported_query = capped_queries
                self.progress_callback(capped_queries, distance)
        self._raise_if_cancelled()

    def _load_dct_basis(self, image_size: tuple[int, int]) -> None:
        if self.sub_basis is not None:
            return
        self.sub_basis = _geoda_dct_sub_basis(image_size[0], image_size[1], self.sub_dim)
        self.sub_basis_torch = torch.from_numpy(self.sub_basis).to(self.device)

    @staticmethod
    def _generate_2d_dct_basis(image_size: tuple[int, int], sub_dim: int) -> np.ndarray:
        return _geoda_dct_sub_basis(image_size[0], image_size[1], sub_dim)

    def is_adversarial(
        self,
        image: torch.Tensor,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
    ) -> bool:
        self._raise_if_cancelled()
        # 硬预算：单次查询会超出剩余预算时终止攻击（由 attack() 捕获并返回最好结果）。
        if self.query_count + 1 > self.max_queries:
            raise _QueryBudgetExhausted
        with torch.no_grad():
            output = self.model(image.to(self.device))
            pred = (output >= 0.5).int()
            prediction = pred.detach().cpu().numpy()
            if target_label is None:
                if clean_label is None:
                    raise ValidationError("无目标 GeoDA 攻击需要提供 clean_label。")
                is_adv = _prediction_changed(prediction, clean_label).all()
            else:
                is_adv = (prediction == target_label).all()
        self._record_queries(1)
        return bool(is_adv)

    def find_random_adversarial(
        self,
        x_orig: torch.Tensor,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
        epsilon: float = 100,
        max_attempts: int = 100,
    ) -> tuple[torch.Tensor, int]:
        del epsilon
        num_calls = 0
        step = 0.02
        perturbed = x_orig.clone().to(self.device)
        while not self.is_adversarial(perturbed, target_label, clean_label):
            self._raise_if_cancelled()
            if num_calls >= max_attempts or self.query_count >= self.max_queries:
                break
            noise = torch.randn_like(x_orig).to(self.device)
            perturbed = x_orig.to(self.device) + num_calls * step * noise
            perturbed = self._clip_image(perturbed)
            num_calls += 1
        return perturbed, num_calls

    def binary_search(
        self,
        x_orig: torch.Tensor,
        x_adv: torch.Tensor,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, int]:
        num_calls = 0
        adv = x_adv.clone().to(self.device)
        cln = x_orig.clone().to(self.device)
        while True:
            self._raise_if_cancelled()
            mid = (cln + adv) / 2.0
            num_calls += 1
            if self.is_adversarial(mid, target_label, clean_label):
                adv = mid
            else:
                cln = mid
            if torch.norm(adv - cln).item() < self.tol:
                break
            if num_calls > 200:
                break
        return adv, num_calls

    def black_grad_batch(
        self,
        x_boundary: torch.Tensor,
        q_max: int,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, int]:
        if self.sub_basis_torch is None:
            raise RuntimeError("GeoDA DCT basis has not been initialized.")
        if self.query_count >= self.max_queries:
            return torch.zeros_like(x_boundary), 0
        # 硬预算：梯度估计批次裁剪到剩余预算内。
        q_budget = min(int(q_max), max(0, self.max_queries - self.query_count))
        if q_budget <= 0:
            raise _QueryBudgetExhausted
        _, channels, height, width = x_boundary.shape
        if target_label is None:
            if clean_label is None:
                raise ValidationError("无目标 GeoDA 攻击需要提供 clean_label。")
            reference = torch.as_tensor(np.asarray(clean_label), device=self.device).reshape(1, -1)
            targeted = False
        else:
            reference = torch.as_tensor(np.asarray(target_label), device=self.device).reshape(1, -1)
            targeted = True
        num_batches = math.ceil(q_budget / self.batch_size)
        last_batch = q_budget - (num_batches - 1) * self.batch_size
        grad_sum: torch.Tensor | None = None
        queries_used = 0
        for batch_index in range(num_batches):
            current_batch_size = last_batch if batch_index == num_batches - 1 else self.batch_size
            if current_batch_size <= 0:
                continue
            noise = torch.randn(self.sub_basis_torch.shape[1], channels * current_batch_size, device=self.device)
            sub_noise = torch.mm(self.sub_basis_torch, noise).t()
            r = sub_noise.reshape(current_batch_size, channels, height, width)
            noisy_boundary = x_boundary.to(self.device) + self.sigma * r
            with torch.no_grad():
                predictions = (self.model(noisy_boundary) >= 0.5).int()
            queries_used += current_batch_size
            self._record_queries(current_batch_size)
            if targeted:
                is_adv = (predictions == reference).all(dim=1)
            else:
                is_adv = (predictions != reference).any(dim=1)
            z = 1.0 - 2.0 * is_adv.float()
            contrib = torch.mm(z.unsqueeze(0), r.reshape(current_batch_size, -1))
            grad_sum = contrib if grad_sum is None else grad_sum + contrib

        if grad_sum is None:
            return torch.zeros_like(x_boundary), queries_used
        grad = -(1.0 / max(q_budget, 1)) * grad_sum
        grad_f = grad.reshape(1, channels, height, width)
        return grad_f, queries_used

    def go_to_boundary(
        self,
        x_orig: torch.Tensor,
        grad: torch.Tensor,
        x_boundary: torch.Tensor,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, int, float]:
        """Walk from x_orig along +grad to the first adversarial point.

        Multi-label adaptation of the official single-label stepping: with an
        exact binary-vector match the adversarial set along a ray is usually a
        narrow interval, which the official fixed-step walk (k * 10 * ||grad||)
        jumps over, freezing the distance. Here the search window is
        (0, d_cur], directions mix the current crossing direction with the
        local normal, and a hit is bracketed by bisection.
        """
        num_calls = 0
        d_cur = float(torch.norm((x_boundary - x_orig).flatten()))
        if self.distance_metric == "linf":
            g = (torch.sign(grad) / torch.norm(grad))[0]
        else:
            g = grad[0]
        g_norm = float(torch.norm(g.flatten()))
        if g_norm < 1e-12 or d_cur < self.tol:
            return x_boundary, 0, d_cur
        g = g / g_norm
        b = (x_boundary - x_orig).flatten() / d_cur
        g_flat = g.flatten()
        directions = [g_flat]
        for alpha in (0.3, 1.0, 3.0):
            direction = b + alpha * g_flat
            direction = direction / torch.norm(direction)
            directions.append(direction)
        adv_pt: torch.Tensor | None = None
        lo_pt: torch.Tensor | None = None
        lo_t = 0.0
        for direction in directions:
            for t in [float(torch.rand(1).item()) * d_cur for _ in range(8)] + [1.3 * d_cur, 1.8 * d_cur]:
                pt = self._clip_image((x_orig.flatten() + t * direction).reshape(x_orig.shape))
                num_calls += 1
                if self.is_adversarial(pt, target_label, clean_label):
                    adv_pt = pt
                    break
                if t <= d_cur and t > lo_t:
                    lo_t, lo_pt = t, pt
            if adv_pt is not None:
                break
        if adv_pt is None:
            return x_boundary, num_calls, d_cur
        hi_pt = adv_pt
        while lo_pt is not None and float(torch.norm(hi_pt - lo_pt)) >= self.tol:
            mid = (lo_pt + hi_pt) / 2.0
            num_calls += 1
            if self.is_adversarial(mid, target_label, clean_label):
                hi_pt = mid
            else:
                lo_pt = mid
            if num_calls > 10000:
                break
        d_new = float(torch.norm((hi_pt - x_orig).flatten()))
        if d_new >= d_cur - 1e-9:
            return x_boundary, num_calls, d_cur
        return hi_pt, num_calls, d_new

    def attack(
        self,
        x_orig: torch.Tensor,
        target_label: np.ndarray | None,
        clean_label: np.ndarray | None = None,
        init_adv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        self._raise_if_cancelled()
        h, w = x_orig.shape[-2:]
        self._load_dct_basis((h, w))
        self.query_count = 0
        self._last_reported_query = -1
        self._record_queries(0, force=True)
        x_orig = x_orig.to(self.device)
        if init_adv is not None:
            x_random = self._clip_image(init_adv.to(self.device))
        else:
            x_random, _ = self.find_random_adversarial(x_orig, target_label, clean_label)
        x_boundary, _ = self.binary_search(x_orig, x_random, target_label, clean_label)
        iteration = round(self.max_queries / 500)
        q_opt_it = int(self.max_queries - iteration * 25)
        q_opt_iter, iterate = self._opt_query_iteration(q_opt_it, iteration, self.mu)
        grad: torch.Tensor | int = 0
        x_adv = x_boundary
        best_adv = x_boundary.detach().clone()
        best_distance = self._compute_distance(x_orig, best_adv)
        for i in range(iterate):
            self._raise_if_cancelled()
            if self.query_count >= self.max_queries:
                break
            t1 = time.time()
            try:
                grad_iter, _ = self.black_grad_batch(x_adv, q_opt_iter[i], target_label, clean_label)
                grad = grad + grad_iter
                x_adv, _, _ = self.go_to_boundary(x_orig, grad, x_adv, target_label, clean_label)
                x_adv, _ = self.binary_search(x_orig, x_adv, target_label, clean_label)
            except _QueryBudgetExhausted:
                break
            t2 = time.time()
            distance = self._compute_distance(x_orig, x_adv)
            if distance <= best_distance:
                best_distance = distance
                best_adv = x_adv.detach().clone()
            l2_distance = self._compute_l2_distance(x_orig, x_adv)
            if self.verbose:
                print(f"Iter {i}: l2_distance={l2_distance:.4f}, queries={self.query_count}, time={t2 - t1:.2f}s")
            self._record_queries(0, force=True, distance=l2_distance)
            if self.query_count >= self.max_queries:
                break
        best_adv = self._clip_image(best_adv)
        return best_adv, min(int(self.query_count), int(self.max_queries))

    def _opt_query_iteration(self, nq: int, t: int, eta: float) -> tuple[list[int], int]:
        coefs = [eta ** (-2 * i / 3) for i in range(t)]
        coefs[0] = coefs[0]
        sum_coefs = sum(coefs)
        opt_q = [round(nq * coefs[i] / sum_coefs) for i in range(t)]
        if opt_q[0] > 80:
            t = t + 1
            opt_q, t = self._opt_query_iteration(nq, t, eta)
        elif opt_q[0] < 50 and t > 1:
            t = t - 1
            opt_q, t = self._opt_query_iteration(nq, t, eta)
        return opt_q, t

    @staticmethod
    def _clip_image(image: torch.Tensor) -> torch.Tensor:
        return torch.clamp(image, 0, 1)

    def _compute_distance(self, x1: torch.Tensor, x2: torch.Tensor) -> float:
        diff = x1 - x2
        if self.distance_metric == "l2":
            return float(torch.norm(diff).item())
        if self.distance_metric == "linf":
            return float(torch.max(torch.abs(diff)).item())
        if self.distance_metric == "l1":
            return float(torch.sum(torch.abs(diff)).item())
        return float(torch.norm(diff).item())

    @staticmethod
    def _compute_l2_distance(x1: torch.Tensor, x2: torch.Tensor) -> float:
        return float(torch.norm(x1 - x2, p=2).item())


@register_attack("geoda")
class GeoDAAttack(ReferenceEquivalentBlackBoxAttack):
    """GeoDA with system adapters while preserving the reference update logic."""

    name = "geoda"
    supported_target_strategies = ["hide_single", "hide_all"]
    target_strategy_dataset_limits = {"hide_single": list(HIDE_SINGLE_DATASETS)}
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 3000, "min": 300},
        "sub_dim": {"type": "int", "default": 75, "min": 1},
        "grad_estimator_batch_size": {"type": "int", "default": 40, "min": 1},
        "sigma": {"type": "float", "default": 0.0002, "min": 0},
        "mu": {"type": "float", "default": 0.6, "min": 0},
        "tol": {"type": "float", "default": 0.01, "min": 0},
        "init_max_queries": {"type": "int", "default": 200, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _int_param(request, "max_queries", 3000, 300)
        _int_param(request, "sub_dim", 75, 1)
        _int_param(request, "grad_estimator_batch_size", 40, 1)
        _float_param(request, "sigma", 0.0002, 0.0)
        _float_param(request, "mu", 0.6, 0.0)
        _float_param(request, "tol", 0.01, 0.0)
        _int_param(request, "init_max_queries", 200, 1)
        _validate_label_only_strategy(request)

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        self._raise_if_cancelled()
        request = self._require_context().request
        original, _ = self._extract_inputs_and_labels(batch)
        probability_model = self._probability_model(model, original.device)
        clean_predictions = self._predict_labels_ge(model=probability_model, inputs=original)
        target_labels = self._target_labels(batch=batch, clean_predictions=clean_predictions)
        adv_inputs = original.detach().clone()
        query_counts: list[int] = []
        distance_values: list[float] = []
        init_modes: list[str] = []
        init_query_counts: list[int] = []
        max_queries = _int_param(request, "max_queries", 3000, 300)
        init_query_budget = _int_param(request, "init_max_queries", 200, 1)
        batch_size = int(original.shape[0])
        batch_query_budget = max_queries * max(batch_size, 1)
        for sample_index in range(int(original.shape[0])):
            self._raise_if_cancelled()
            target = self._target_numpy(
                target_labels=target_labels,
                clean_predictions=clean_predictions,
                sample_index=sample_index,
                none_for_untargeted=True,
            )

            def report_query_progress(current_queries: int, current_distance: float | None = None) -> None:
                used_queries = sum(query_counts) + min(max(int(current_queries), 0), max_queries)
                progress = self._build_query_progress_payload(
                    current_queries=used_queries,
                    total_queries=batch_query_budget,
                    batch_size=batch_size,
                )
                self._require_context().metadata["_progress"] = progress
                reporter.report_step(
                    step=used_queries,
                    loss=current_distance,
                    perturbation=current_distance,
                    success_rate=None,
                    extra={"progress": progress},
                )

            init_adv, init_queries, init_mode = resolve_initial_adversarial(
                request=request,
                probability_model=probability_model,
                device=original.device,
                sample_chw=original[sample_index].detach().cpu().numpy(),
                target_bin=target,
                label_names=list(OBJECT_CATEGORIES),
                cancel_check=self._raise_if_cancelled,
                max_queries=init_query_budget,
            )
            init_modes.append(init_mode)
            init_query_counts.append(int(init_queries))
            if init_mode == "failed":
                distance_values.append(float("inf"))
                query_counts.append(0)  # 初始化查询不计入最终查询次数
                continue
            attacker = _GeoDAMultiLabelAdapted(
                probability_model,
                device=original.device,
                sub_dim=_int_param(request, "sub_dim", 75, 1),
                grad_estimator_batch_size=_int_param(request, "grad_estimator_batch_size", 40, 1),
                sigma=_float_param(request, "sigma", 0.0002, 0.0),
                mu=_float_param(request, "mu", 0.6, 0.0),
                tol=_float_param(request, "tol", 0.01, 0.0),
                # 初始化查询（YOLO/随机扰动验证）不计入最终查询次数，
                # 攻击阶段独立使用完整查询预算。
                max_queries=max_queries,
                distance_metric=_constraint_from_norm(request.norm),
                verbose=False,
                progress_callback=report_query_progress,
                cancel_callback=self._raise_if_cancelled,
            )
            adv, queries = attacker.attack(
                original[sample_index : sample_index + 1].detach(),
                target,
                clean_predictions[sample_index : sample_index + 1].detach().cpu().numpy(),
                init_adv=(
                    torch.as_tensor(init_adv, device=original.device, dtype=original.dtype).unsqueeze(0)
                    if init_adv is not None
                    else None
                ),
            )
            adv_inputs[sample_index] = self._clamp(adv.detach().to(original.device, dtype=original.dtype).squeeze(0))
            distance = float(
                self._distance_for_norm(
                    original[sample_index : sample_index + 1],
                    adv_inputs[sample_index : sample_index + 1],
                    request.norm,
                )[0].item()
            )
            distance_values.append(distance)
            # 上报查询次数仅统计攻击阶段对受测模型的查询（初始化不计入）。
            query_counts.append(min(int(queries), max_queries))
        losses = self._report_final(
            reporter=reporter,
            original=original,
            adv_inputs=adv_inputs,
            query_counts=query_counts,
        )
        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "attack_setting": self.attack_setting,
                "reference": "black_adversarial_attack/geoda_multilabel.py",
                "queries": query_counts,
                "distance_values": distance_values,
                "init_modes": init_modes,
                "init_queries": init_query_counts,
                "adaptation": "device/io wrappers only; GeoDA query allocation and boundary logic preserved",
            },
        )


def _boundary_preprocess_n_2_t(x: np.ndarray, *, device: torch.device) -> torch.Tensor:
    array = np.asarray(x)
    if array.ndim == 3:
        array = np.expand_dims(array, axis=0)
    return torch.from_numpy(array).float().to(device)


def _boundary_attack_core(
    *,
    initial_sample: np.ndarray,
    target_sample: np.ndarray,
    model: torch.nn.Module,
    max_test: int,
    l2_threshold: float | None,
    best_l2: float,
    device: torch.device,
    progress_callback: Callable[[int, float | None], None] | None = None,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[float, int, np.ndarray]:
    """Foolbox-official BoundaryAttack (Brendel et al., ICLR 2018), multi-label.

    Spherical tangent step + source step proposal, windowed success-rate
    adaptation (spherical queue 100 / source queue 30, thresholds 0.5/0.2 and
    0.25/0.1, factor 1.5, stats every 10 steps), acceptance = adversarial AND
    strictly closer, candidates clipped to [0, 1]. The adversarial decision is
    the multi-label binarised prediction equal to the initial sample's
    prediction. Stops on query budget, l2_threshold (distance lower bound) or
    source_step < 1e-7.
    """
    def raise_if_cancelled() -> None:
        if cancel_callback is not None:
            cancel_callback()

    raise_if_cancelled()
    classifier = model.eval()
    x0 = _boundary_preprocess_n_2_t(target_sample, device=device)
    adv = _boundary_preprocess_n_2_t(initial_sample, device=device)
    final_adv = adv.detach().cpu()

    def l2_to_origin(candidate: torch.Tensor) -> float:
        return float(torch.norm((candidate - x0).flatten()).item())

    with torch.no_grad():
        attack_class = (classifier(adv).cpu().numpy() >= 0.5).astype(np.int64)
        target_class = (classifier(x0).cpu().numpy() >= 0.5).astype(np.int64)
    if np.all(attack_class == target_class):
        return 0.0, 0, initial_sample

    def is_adversarial(candidate: torch.Tensor) -> bool:
        raise_if_cancelled()
        with torch.no_grad():
            prediction = classifier(candidate).cpu().numpy()
        return bool(np.all((prediction >= 0.5).astype(np.int64) == attack_class))

    n_calls = 0
    best_l2_seen = min(float(best_l2), l2_to_origin(adv))
    report_interval = max(max_test // 100, 1)
    last_reported = -1

    def report_progress(force: bool = False) -> None:
        nonlocal last_reported
        if progress_callback is None:
            raise_if_cancelled()
            return
        if force or n_calls >= max_test or n_calls - last_reported >= report_interval:
            progress_callback(n_calls, best_l2_seen if math.isfinite(best_l2_seen) else None)
            last_reported = n_calls
        raise_if_cancelled()

    # Initial phase: march along the ray towards the original image until the
    # step stays adversarial (same role as the reference init_attack).
    epsilon = 1.0
    while n_calls < max_test:
        raise_if_cancelled()
        trial = torch.clamp(adv + epsilon * (x0 - adv), 0.0, 1.0)
        n_calls += 1
        if is_adversarial(trial):
            adv = trial
            break
        epsilon *= 0.9
        if epsilon < 1e-9:
            break
    current_l2 = l2_to_origin(adv)
    if current_l2 < best_l2_seen:
        best_l2_seen = current_l2
        final_adv = adv.detach().cpu()
    report_progress(force=True)

    spherical_step = 1e-2
    source_step = 1e-2
    step_adaptation = 1.5
    stats_spherical = np.full(100, np.nan)
    stats_source = np.full(30, np.nan)
    sp_i = 0
    so_i = 0

    step = 0
    while n_calls < max_test:
        raise_if_cancelled()
        step += 1
        unnorm = (x0 - adv).flatten()
        src_norm = float(torch.norm(unnorm).item())
        if src_norm < 1e-12:
            break
        src_dir = unnorm / src_norm

        eta = torch.randn(unnorm.shape, device=unnorm.device, dtype=unnorm.dtype)
        eta = eta - torch.dot(eta, src_dir) * src_dir
        eta_norm = float(torch.norm(eta).item())
        if eta_norm < 1e-12:
            # Degenerate tangent space (e.g. 1-pixel inputs): fall back to a
            # pure radial step so the loop still consumes query budget.
            eta = torch.zeros_like(unnorm)
        else:
            eta = eta * (spherical_step * src_norm / eta_norm)
        distance = float(np.sqrt(spherical_step * spherical_step + 1.0))
        sph = x0.flatten() + (eta - unnorm) / distance
        spherical_cand = torch.clamp(sph, 0.0, 1.0).view_as(x0)

        new_src = (x0 - spherical_cand).flatten()
        new_norm = float(torch.norm(new_src).item())
        if new_norm < 1e-12:
            cand = spherical_cand
        else:
            lengths = source_step * src_norm + new_norm - src_norm
            lengths = max(lengths, 0.0) / new_norm
            cand = torch.clamp((spherical_cand.flatten() + lengths * new_src).view_as(x0), 0.0, 1.0)

        adv_flag = is_adversarial(cand)
        n_calls += 1
        if adv_flag and l2_to_origin(cand) < src_norm:
            adv = cand
            current_l2 = l2_to_origin(adv)
            if current_l2 < best_l2_seen:
                best_l2_seen = current_l2
                final_adv = adv.detach().cpu()
                report_progress(force=True)
        report_progress()

        if step % 10 == 0 and n_calls < max_test:
            sph_flag = is_adversarial(spherical_cand)
            n_calls += 1
            stats_spherical[sp_i] = 1.0 if sph_flag else 0.0
            sp_i = (sp_i + 1) % stats_spherical.size
            stats_source[so_i] = 1.0 if adv_flag else 0.0
            so_i = (so_i + 1) % stats_source.size
            if not np.isnan(stats_spherical).any():
                ratio = float(np.nanmean(stats_spherical))
                if ratio > 0.5:
                    spherical_step *= step_adaptation
                    source_step *= step_adaptation
                    stats_spherical[:] = np.nan
                    sp_i = 0
                elif ratio < 0.2:
                    spherical_step /= step_adaptation
                    stats_spherical[:] = np.nan
                    sp_i = 0
            if not np.isnan(stats_source).any():
                ratio = float(np.nanmean(stats_source))
                if ratio > 0.25:
                    source_step *= step_adaptation
                    stats_source[:] = np.nan
                    so_i = 0
                elif ratio < 0.1:
                    source_step /= step_adaptation
                    stats_source[:] = np.nan
                    so_i = 0

        if source_step < 1e-7:
            break
        if l2_threshold is not None and best_l2_seen <= l2_threshold:
            break

    report_progress(force=True)
    return best_l2_seen, n_calls, final_adv.squeeze(0).numpy()


@register_attack("boundary_attack")
class BoundaryAttack(ReferenceEquivalentBlackBoxAttack):
    """Boundary Attack with system adapters while preserving the reference loop."""

    name = "boundary_attack"
    supported_norms = [L2]
    supported_target_strategies = ["hide_single", "hide_all"]
    target_strategy_dataset_limits = {"hide_single": list(HIDE_SINGLE_DATASETS)}
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 3000, "min": 1},
        "init_attempts": {"type": "int", "default": 100, "min": 1},
        "l2_threshold": {"type": "float", "default": None, "min": 0, "nullable": True},
        "init_max_queries": {"type": "int", "default": 200, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _int_param(request, "init_attempts", 100, 1)
        if request.extra_params.get("l2_threshold") is not None:
            _float_param(request, "l2_threshold", 0.0, 0.0)
        _int_param(request, "init_max_queries", 200, 1)
        _validate_label_only_strategy(request)

    def run(
        self,
        *,
        batch: dict[str, torch.Tensor],
        model: torch.nn.Module,
        reporter: BaseReporter,
    ) -> AttackArtifacts:
        self._raise_if_cancelled()
        request = self._require_context().request
        original, _ = self._extract_inputs_and_labels(batch)
        probability_model = self._probability_model(model, original.device)
        clean_predictions = self._predict_labels_ge(model=probability_model, inputs=original)
        target_labels = self._target_labels(batch=batch, clean_predictions=clean_predictions)
        adv_inputs = original.detach().clone()
        query_counts: list[int] = []
        distance_success_mask: list[bool] = []
        distance_values: list[float] = []
        init_modes: list[str] = []
        init_query_counts: list[int] = []
        max_queries = _int_param(request, "max_queries", 3000, 1)
        init_query_budget = _int_param(request, "init_max_queries", 200, 1)
        batch_query_budget = max_queries * max(int(original.shape[0]), 1)
        threshold_value = (
            None
            if request.extra_params.get("l2_threshold") is None
            else _float_param(request, "l2_threshold", 0.0, 0.0)
        )
        for sample_index in range(int(original.shape[0])):
            self._raise_if_cancelled()
            target = (
                target_labels[sample_index : sample_index + 1] if target_labels is not None else None
            )
            target_np = (
                target.detach().cpu().numpy() if target is not None else None
            )
            init_adv_np, init_queries, init_mode = resolve_initial_adversarial(
                request=request,
                probability_model=probability_model,
                device=original.device,
                sample_chw=original[sample_index].detach().cpu().numpy(),
                target_bin=target_np,
                label_names=list(OBJECT_CATEGORIES),
                cancel_check=self._raise_if_cancelled,
                max_queries=init_query_budget,
            )
            init_modes.append(init_mode)
            init_query_counts.append(int(init_queries))
            if init_mode == "failed":
                distance_values.append(float("inf"))
                if threshold_value is not None:
                    distance_success_mask.append(False)
                query_counts.append(0)  # 初始化查询不计入最终查询次数
                continue
            if init_adv_np is not None:
                initial = torch.as_tensor(
                    init_adv_np, device=original.device, dtype=original.dtype
                ).unsqueeze(0)
            else:
                initial = self._find_initial_sample(
                    probability_model=probability_model,
                    original=original[sample_index : sample_index + 1],
                    clean_predictions=clean_predictions[sample_index : sample_index + 1],
                    target_labels=target,
                    max_attempts=_int_param(request, "init_attempts", 100, 1),
                )
            if initial is None:
                distance_values.append(float("inf"))
                if threshold_value is not None:
                    distance_success_mask.append(False)
                query_counts.append(0)  # 初始化查询不计入最终查询次数
                continue

            def report_query_progress(current_queries: int, current_l2: float | None = None) -> None:
                used_queries = sum(query_counts) + min(max(int(current_queries), 0), max_queries)
                progress = self._build_query_progress_payload(
                    current_queries=used_queries,
                    total_queries=batch_query_budget,
                    batch_size=int(original.shape[0]),
                )
                self._require_context().metadata["_progress"] = progress
                reporter.report_step(
                    step=used_queries,
                    loss=current_l2,
                    perturbation=current_l2,
                    success_rate=None,
                    extra={"progress": progress},
                )

            l2_value, queries, adv = _boundary_attack_core(
                initial_sample=initial.detach().cpu().numpy(),
                target_sample=original[sample_index].detach().cpu().numpy(),
                model=probability_model,
                max_test=max_queries,
                l2_threshold=threshold_value,
                best_l2=float("inf"),
                device=original.device,
                progress_callback=report_query_progress,
                cancel_callback=self._raise_if_cancelled,
            )
            adv_inputs[sample_index] = torch.as_tensor(adv, device=original.device, dtype=original.dtype)
            adv_inputs[sample_index] = self._clamp(adv_inputs[sample_index])
            distance_values.append(float(l2_value))
            if threshold_value is not None:
                distance_success_mask.append(bool(math.isfinite(l2_value) and l2_value <= threshold_value))
            # 上报查询次数仅统计攻击阶段对受测模型的查询（初始化不计入）。
            query_counts.append(min(int(queries), max_queries))
        losses = self._report_final(
            reporter=reporter,
            original=original,
            adv_inputs=adv_inputs,
            query_counts=query_counts,
        )
        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "attack_setting": self.attack_setting,
                "reference": "black_adversarial_attack/boundary_attack_resnet.py",
                "queries": query_counts,
                "distance_values": distance_values,
                "distance_threshold": threshold_value,
                "init_modes": init_modes,
                "init_queries": init_query_counts,
                **({"distance_success_mask": distance_success_mask} if threshold_value is not None else {}),
                "adaptation": "device/io/init wrappers only; Boundary epsilon/delta loop preserved",
            },
        )

    def _find_initial_sample(
        self,
        *,
        probability_model: torch.nn.Module,
        original: torch.Tensor,
        clean_predictions: torch.Tensor,
        target_labels: torch.Tensor | None,
        max_attempts: int,
    ) -> torch.Tensor | None:
        lower, upper = self._get_clip_bounds()
        for attempt in range(max_attempts):
            self._raise_if_cancelled()
            if attempt == 0:
                candidate = self._clamp((lower + upper) - original)
            elif attempt == 1:
                candidate = torch.full_like(original, upper)
            elif attempt == 2:
                candidate = torch.full_like(original, lower)
            else:
                candidate = torch.empty_like(original).uniform_(lower, upper)
            prediction = self._predict_labels_ge(model=probability_model, inputs=candidate)
            if target_labels is None:
                if prediction.ne(clean_predictions).any(dim=1).item():
                    return candidate.detach()
            elif prediction.eq(target_labels.to(prediction.dtype)).all(dim=1).item():
                return candidate.detach()
        return None
