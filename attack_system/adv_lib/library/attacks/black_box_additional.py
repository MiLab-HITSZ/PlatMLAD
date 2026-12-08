"""Additional reference-adapted black-box attacks."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from adv_lib.core.constants import L2, LINF
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.black_box_decision import (
    ReferenceEquivalentBlackBoxAttack,
    _as_bool,
    _constraint_from_norm,
    _float_param,
    _hsja_binary_search_batch,
    _hsja_clip_image,
    _hsja_compute_distance,
    _hsja_compute_l2_distance,
    _hsja_decision_function,
    _hsja_initialize,
    _hsja_select_delta,
    _hsja_should_stop_for_distance,
    _int_param,
    _QueryBudgetExhausted,
    _resolve_early_stop_threshold,
    _validate_label_only_strategy,
)
from adv_lib.library.attacks.registry import register_attack
from adv_lib.library.attacks.yolo_init import HIDE_SINGLE_DATASETS, resolve_initial_adversarial
from adv_lib.library.datasets.voc_adapter import OBJECT_CATEGORIES
from adv_lib.schemas.attack_request import AttackRequest


def _raise_if_cancelled(cancel_callback: Callable[[], None] | None) -> None:
    if cancel_callback is not None:
        cancel_callback()


def _ensure_2d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 1:
        return array.reshape(1, -1)
    return array


def _expand_label(label: np.ndarray, batch_size: int) -> np.ndarray:
    label = _ensure_2d(label)
    if label.shape[0] == batch_size:
        return label
    if label.shape[0] == 1:
        return np.repeat(label, batch_size, axis=0)
    raise ValidationError("标签批次维度与模型输出不一致。")


def _score_loss_from_outputs(
    outputs: np.ndarray,
    *,
    target_label: np.ndarray | None,
    clean_label: np.ndarray | None,
) -> np.ndarray:
    outputs = _ensure_2d(np.asarray(outputs, dtype=np.float64))
    if target_label is None:
        if clean_label is None:
            raise ValidationError("无目标黑盒攻击需要提供 clean_label。")
        clean = _expand_label(clean_label, outputs.shape[0])
        margins = np.where(clean > 0.5, outputs - 0.5, 0.5 - outputs)
        return np.maximum(margins, 0.0).min(axis=1)

    target = _expand_label(target_label, outputs.shape[0])
    target_positive = target > 0.5
    fit = outputs - 0.5
    fit[target_positive] = -fit[target_positive]
    fit[fit < 0.0] = 0.0
    return fit.sum(axis=1)


def _score_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    *,
    target_label: np.ndarray | None,
    clean_label: np.ndarray | None,
) -> np.ndarray:
    with torch.no_grad():
        outputs = model(inputs).detach().cpu().numpy()
    return _score_loss_from_outputs(outputs, target_label=target_label, clean_label=clean_label)


def _target_and_clean(
    attack: ReferenceEquivalentBlackBoxAttack,
    *,
    target_labels: torch.Tensor | None,
    clean_predictions: torch.Tensor,
    sample_index: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    target = attack._target_numpy(
        target_labels=target_labels,
        clean_predictions=clean_predictions,
        sample_index=sample_index,
        none_for_untargeted=True,
    )
    clean = clean_predictions[sample_index : sample_index + 1].detach().cpu().numpy()
    return target, clean


def _p_selection(p_init: float, iteration: int, n_iters: int) -> float:
    scaled = int(iteration / max(n_iters, 1) * 10000)
    if 10 < scaled <= 50:
        return p_init / 2
    if 50 < scaled <= 200:
        return p_init / 4
    if 200 < scaled <= 500:
        return p_init / 8
    if 500 < scaled <= 1000:
        return p_init / 16
    if 1000 < scaled <= 2000:
        return p_init / 32
    if 2000 < scaled <= 4000:
        return p_init / 64
    if 4000 < scaled <= 6000:
        return p_init / 128
    if 6000 < scaled <= 8000:
        return p_init / 256
    if 8000 < scaled <= 10000:
        return p_init / 512
    return p_init


def _simba_single(
    *,
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    max_queries: int,
    epsilon: float,
    max_changes: int | None = None,
    seed: int,
    cancel_callback: Callable[[], None] | None = None,
    progress_callback: Callable[[int, float | None], None] | None = None,
) -> tuple[torch.Tensor, int]:
    with torch.random.fork_rng(devices=[]):
        _raise_if_cancelled(cancel_callback)
        torch.manual_seed(seed)
        np.random.seed(seed)
        x = image.detach().clone()
        n_dims = x.reshape(1, -1).shape[1]
        perm = torch.randperm(n_dims, device=x.device)
        last_loss = float(_score_loss(model, x, target_label=target_label, clean_label=clean_label)[0])
        evaluation_num = 1
        report_interval = max(int(max_queries) // 100, 1)
        last_reported_query = -1
        changed = 0
        best_adv: torch.Tensor | None = None
        best_distance = float("inf")

        def remember_if_adversarial(candidate: torch.Tensor, loss: float) -> None:
            nonlocal best_adv, best_distance
            if loss > 0.0:
                return
            distance = float((candidate - image).detach().abs().amax().item())
            if distance <= best_distance:
                best_distance = distance
                best_adv = candidate.detach().clone()

        def report_progress(*, force: bool = False) -> None:
            nonlocal last_reported_query
            if progress_callback is None:
                return
            if (
                not force
                and evaluation_num < max_queries
                and evaluation_num - last_reported_query < report_interval
            ):
                return
            current_l2 = float((x - image).detach().reshape(x.shape[0], -1).norm(p=2, dim=1).mean().item())
            progress_callback(evaluation_num, current_l2)
            last_reported_query = evaluation_num

        remember_if_adversarial(x, last_loss)
        report_progress(force=True)

        for iteration in range(min(max_queries, n_dims)):
            _raise_if_cancelled(cancel_callback)
            if (
                evaluation_num > max_queries
                or last_loss <= 0.0
                or (max_changes is not None and changed > max_changes)
            ):
                report_progress(force=True)
                return (best_adv if best_adv is not None else x).squeeze(0), evaluation_num

            diff = torch.zeros(n_dims, device=x.device, dtype=x.dtype)
            diff[int(perm[iteration].item())] = epsilon
            diff = diff.view_as(x)

            left = (x - diff).clamp(0, 1)
            left_loss = float(_score_loss(model, left, target_label=target_label, clean_label=clean_label)[0])
            evaluation_num += 1
            left_improved = left_loss < last_loss
            if left_improved:
                x = left
                last_loss = left_loss
                changed += 1
                remember_if_adversarial(x, last_loss)
            report_progress()
            if not left_improved:
                _raise_if_cancelled(cancel_callback)
                right = (x + diff).clamp(0, 1)
                right_loss = float(_score_loss(model, right, target_label=target_label, clean_label=clean_label)[0])
                evaluation_num += 1
                if right_loss < last_loss:
                    x = right
                    last_loss = right_loss
                    changed += 1
                    remember_if_adversarial(x, last_loss)
                report_progress()

        report_progress(force=True)
        return (best_adv if best_adv is not None else x).squeeze(0), evaluation_num


def _square_attack_linf(
    *,
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    epsilon: float,
    max_queries: int,
    p_init: float,
    cancel_callback: Callable[[], None] | None = None,
    progress_callback: Callable[[int, float | None], None] | None = None,
) -> tuple[torch.Tensor, int]:
    _raise_if_cancelled(cancel_callback)
    np.random.seed(123)
    device = image.device
    dtype = image.dtype
    x = image.detach().cpu().numpy()
    min_val, max_val = 0.0, 1.0
    _, channels, height, width = x.shape
    n_features = channels * height * width
    init_delta = np.random.choice([-epsilon, epsilon], size=[x.shape[0], channels, 1, width])
    x_best = np.clip(x + init_delta, min_val, max_val)
    loss_min = _score_loss(
        model,
        torch.as_tensor(x_best, device=device, dtype=dtype),
        target_label=target_label,
        clean_label=clean_label,
    )
    evaluation_num = 1
    report_interval = max(int(max_queries) // 100, 1)
    last_reported_query = -1
    n_iters = max(max_queries, 1)
    best_adv: np.ndarray | None = None
    best_distance = float("inf")

    def remember_if_adversarial(candidate: np.ndarray, loss_value: float) -> None:
        nonlocal best_adv, best_distance
        if loss_value > 0.0:
            return
        distance = float(np.max(np.abs(candidate - x)))
        if distance <= best_distance:
            best_distance = distance
            best_adv = candidate.copy()

    def report_progress(candidate: np.ndarray | None = None, *, force: bool = False) -> None:
        nonlocal last_reported_query
        if progress_callback is None:
            return
        if (
            not force
            and evaluation_num < max_queries
            and evaluation_num - last_reported_query < report_interval
        ):
            return
        current = x_best if candidate is None else candidate
        current_l2 = float(np.linalg.norm((current - x).reshape(current.shape[0], -1), axis=1).mean())
        progress_callback(evaluation_num, current_l2)
        last_reported_query = evaluation_num

    remember_if_adversarial(x_best, float(loss_min[0]))
    report_progress(force=True)

    for iteration in range(n_iters - 1):
        _raise_if_cancelled(cancel_callback)
        if evaluation_num >= max_queries or float(loss_min[0]) <= 0.0:
            report_progress(force=True)
            break
        x_curr = x
        x_best_curr = x_best.copy()
        loss_min_curr = loss_min.copy()
        deltas = x_best_curr - x_curr
        p = _p_selection(p_init, iteration, n_iters)

        s = int(round(np.sqrt(p * n_features / channels)))
        s = min(max(s, 1), max(height - 1, 1), max(width - 1, 1))
        center_h = np.random.randint(0, max(height - s, 1))
        center_w = np.random.randint(0, max(width - s, 1))
        x_curr_window = x_curr[0, :, center_h : center_h + s, center_w : center_w + s]
        x_best_window = x_best_curr[0, :, center_h : center_h + s, center_w : center_w + s]
        attempts = 0
        while (
            np.sum(
                np.abs(
                    np.clip(
                        x_curr_window + deltas[0, :, center_h : center_h + s, center_w : center_w + s],
                        min_val,
                        max_val,
                    )
                    - x_best_window
                )
                < 1e-7
            )
            == channels * s * s
            and attempts < 20
        ):
            _raise_if_cancelled(cancel_callback)
            deltas[0, :, center_h : center_h + s, center_w : center_w + s] = np.random.choice(
                [-epsilon, epsilon],
                size=[channels, 1, 1],
            )
            attempts += 1

        x_new = np.clip(x_curr + deltas, min_val, max_val)
        loss = _score_loss(
            model,
            torch.as_tensor(x_new, device=device, dtype=dtype),
            target_label=target_label,
            clean_label=clean_label,
        )
        evaluation_num += 1
        if float(loss[0]) <= 0.0:
            remember_if_adversarial(x_new, float(loss[0]))
            selected = best_adv if best_adv is not None else x_new
            report_progress(selected, force=True)
            return torch.as_tensor(selected[0], device=device, dtype=dtype), evaluation_num

        improved = loss <= loss_min_curr
        if bool(improved[0]):
            loss_min = loss
            x_best = x_new
            remember_if_adversarial(x_best, float(loss_min[0]))
        report_progress()

    selected = best_adv if best_adv is not None else x_best
    report_progress(selected, force=True)
    return torch.as_tensor(selected[0], device=device, dtype=dtype), evaluation_num


def _zoo_loss_run(
    *,
    input_hwc: torch.Tensor,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    model: torch.nn.Module,
    modifier: torch.Tensor,
    const: float,
    keep_first_perturbed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    with torch.inference_mode():
        perturbed = torch.clamp(input_hwc + modifier, 0, 1)
        outputs = model(perturbed.permute(0, 3, 1, 2).float())
        l2 = torch.norm(perturbed - input_hwc, p=2, dim=(1, 2, 3)).cpu().numpy()
        outputs_np = outputs.cpu().numpy()
        first_perturbed = perturbed[0].cpu().numpy().copy() if keep_first_perturbed else None
    label_loss = _score_loss_from_outputs(
        outputs_np,
        target_label=target_label,
        clean_label=clean_label,
    ) * const
    return l2 + label_loss, l2, label_loss, first_perturbed


def _zoo_evaluate_modifier_array(
    *,
    input_hwc: torch.Tensor,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    model: torch.nn.Module,
    modifier_array: np.ndarray,
    const: float,
    query_batch_size: int,
    cancel_callback: Callable[[], None] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    objectives: list[np.ndarray] = []
    l2_values: list[np.ndarray] = []
    label_losses: list[np.ndarray] = []
    first_perturbed_hwc: np.ndarray | None = None
    safe_query_batch_size = max(int(query_batch_size), 1)
    device = input_hwc.device
    dtype = input_hwc.dtype
    view_shape = (-1,) + tuple(input_hwc.size()[1:])

    for start in range(0, int(modifier_array.shape[0]), safe_query_batch_size):
        _raise_if_cancelled(cancel_callback)
        end = min(start + safe_query_batch_size, int(modifier_array.shape[0]))
        modifier = torch.as_tensor(modifier_array[start:end], device=device, dtype=dtype).view(view_shape)
        objective_chunk, l2_chunk, label_loss_chunk, first_perturbed = _zoo_loss_run(
            input_hwc=input_hwc,
            target_label=target_label,
            clean_label=clean_label,
            model=model,
            modifier=modifier,
            const=const,
            keep_first_perturbed=start == 0,
        )
        objectives.append(objective_chunk)
        l2_values.append(l2_chunk)
        label_losses.append(label_loss_chunk)
        if first_perturbed is not None:
            first_perturbed_hwc = first_perturbed
        del modifier

    if first_perturbed_hwc is None:
        first_perturbed_hwc = input_hwc[0].detach().cpu().numpy().copy()
    return (
        np.concatenate(objectives, axis=0),
        np.concatenate(l2_values, axis=0),
        np.concatenate(label_losses, axis=0),
        first_perturbed_hwc,
    )


def _zoo_l2_attack(
    *,
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    max_queries: int,
    max_iters: int,
    batch_size: int,
    query_batch_size: int,
    const: float,
    step_size: float,
    finite_diff: float,
    cancel_callback: Callable[[], None] | None = None,
    progress_callback: Callable[[int, float | None], None] | None = None,
) -> tuple[torch.Tensor, int]:
    _raise_if_cancelled(cancel_callback)
    device = image.device
    input_hwc = image.detach().permute(0, 2, 3, 1).to(device)
    var_len = input_hwc.reshape(-1).numel()
    current_batch = min(max(batch_size, 1), var_len)
    real_modifier = torch.zeros_like(input_hwc)
    mt = np.zeros(var_len, dtype=np.float32)
    vt = np.zeros(var_len, dtype=np.float32)
    adam_epoch = np.ones(var_len, dtype=np.int32)
    best_adv_hwc: np.ndarray | None = None
    best_adv_l2 = float("inf")
    best_candidate_hwc = input_hwc[0].detach().cpu().numpy().copy()
    best_objective = float("inf")
    qnum = 0
    report_interval = max(int(max_queries) // 100, 1)
    last_reported_query = -1
    beta1, beta2 = 0.9, 0.999

    original_hwc = input_hwc[0].detach().cpu().numpy()

    def report_progress(candidate_hwc: np.ndarray | None = None, *, force: bool = False) -> None:
        nonlocal last_reported_query
        if progress_callback is None:
            return
        if not force and qnum < max_queries and qnum - last_reported_query < report_interval:
            return
        current = best_adv_hwc if best_adv_hwc is not None else best_candidate_hwc
        if candidate_hwc is not None:
            current = candidate_hwc
        current_l2 = float(np.linalg.norm(current - original_hwc))
        progress_callback(qnum, current_l2)
        last_reported_query = qnum

    for _ in range(max(max_iters, 1)):
        _raise_if_cancelled(cancel_callback)
        if qnum >= max_queries:
            break
        var_list = np.arange(var_len, dtype=np.int32)
        indices = var_list[np.random.choice(var_list.size, current_batch, replace=False)]
        var = np.repeat(real_modifier.detach().cpu().numpy(), current_batch * 2 + 1, axis=0)
        for item_index, flat_index in enumerate(indices):
            var[item_index * 2 + 1].reshape(-1)[flat_index] += finite_diff
            var[item_index * 2 + 2].reshape(-1)[flat_index] -= finite_diff
        objective, l2_values, label_losses, candidate_hwc = _zoo_evaluate_modifier_array(
            input_hwc=input_hwc,
            target_label=target_label,
            clean_label=clean_label,
            model=model,
            modifier_array=var,
            const=const,
            query_batch_size=query_batch_size,
            cancel_callback=cancel_callback,
        )
        qnum += current_batch * 2
        if float(objective[0]) <= best_objective:
            best_objective = float(objective[0])
            best_candidate_hwc = candidate_hwc.copy()
        if float(label_losses[0]) <= 0.0 and float(l2_values[0]) <= best_adv_l2:
            best_adv_l2 = float(l2_values[0])
            best_adv_hwc = candidate_hwc.copy()
        report_progress()
        if qnum >= max_queries or float(label_losses[0]) <= 0.0:
            selected = best_adv_hwc if best_adv_hwc is not None else best_candidate_hwc
            report_progress(selected, force=True)
            return torch.as_tensor(selected.transpose(2, 0, 1), device=image.device, dtype=image.dtype), qnum

        modifier_numpy = real_modifier.detach().cpu().numpy()
        flat_modifier = modifier_numpy.reshape(-1)
        for item_index, flat_index in enumerate(indices):
            _raise_if_cancelled(cancel_callback)
            grad = (label_losses[item_index * 2 + 1] - label_losses[item_index * 2 + 2]) / 0.1
            mt[flat_index] = beta1 * mt[flat_index] + (1 - beta1) * grad
            vt[flat_index] = beta2 * vt[flat_index] + (1 - beta2) * (grad * grad)
            corr = math.sqrt(1 - beta2 ** adam_epoch[flat_index]) / (1 - beta1 ** adam_epoch[flat_index])
            flat_modifier[flat_index] -= step_size * corr * mt[flat_index] / (math.sqrt(vt[flat_index]) + 1e-8)
            adam_epoch[flat_index] += 1
        real_modifier = torch.as_tensor(modifier_numpy, device=device, dtype=input_hwc.dtype).view_as(real_modifier)
        del var, objective, l2_values, label_losses, candidate_hwc, modifier_numpy, flat_modifier

    if best_adv_hwc is not None:
        report_progress(best_adv_hwc, force=True)
        return torch.as_tensor(best_adv_hwc.transpose(2, 0, 1), device=image.device, dtype=image.dtype), qnum
    report_progress(best_candidate_hwc, force=True)
    return torch.as_tensor(best_candidate_hwc.transpose(2, 0, 1), device=image.device, dtype=image.dtype), qnum


def _qeba_approximate_gradient(
    *,
    model: torch.nn.Module,
    sample: np.ndarray,
    num_evals: int,
    delta: float,
    params: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    _raise_if_cancelled(params.get("cancel_callback"))
    clip_max, clip_min = params["clip_max"], params["clip_min"]
    if params["constraint"] == "l2":
        # Official QEBA-S spatial basis: per-channel low-resolution Gaussian
        # grid (H/factor, W/factor) upsampled bilinearly (align_corners=True).
        low_h, low_w = params["shape_low"]
        rv_low = np.random.randn(num_evals, params["shape"][2], low_h, low_w).astype(np.float32)
        rv_ten = torch.from_numpy(rv_low)
        rv_ten = F.interpolate(
            rv_ten,
            size=[params["shape"][0], params["shape"][1]],
            mode="bilinear",
            align_corners=True,
        )
        rv = np.transpose(rv_ten.numpy(), (0, 2, 3, 1))
    elif params["constraint"] == "linf":
        rv = np.random.uniform(low=-1, high=1, size=[num_evals] + list(params["shape"]))
    else:
        raise ValueError(f"Unknown constraint: {params['constraint']}")

    rv = rv / np.sqrt(np.sum(rv**2, axis=(1, 2, 3), keepdims=True))
    perturbed = _hsja_clip_image(sample + delta * rv, clip_min, clip_max)
    rv = (perturbed - sample) / delta
    decisions = _hsja_decision_function(model=model, images=perturbed, params=params, device=device)
    _raise_if_cancelled(params.get("cancel_callback"))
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


def _qeba_geometric_progression_for_stepsize(
    *,
    x: np.ndarray,
    update: np.ndarray,
    dist: float,
    model: torch.nn.Module,
    params: dict[str, Any],
    device: torch.device,
) -> tuple[float, int]:
    _raise_if_cancelled(params.get("cancel_callback"))
    if not np.all(np.isfinite(update)):
        return 0.0, 0
    epsilon = dist / np.sqrt(params["cur_iter"])
    num_queries = 0

    def is_adversarial(eps: float) -> np.ndarray:
        new_x = x + eps * update
        return _hsja_decision_function(model=model, images=new_x[None], params=params, device=device)

    while not _as_bool(is_adversarial(epsilon)):
        _raise_if_cancelled(params.get("cancel_callback"))
        epsilon /= 2.0
        num_queries += 1
        query_counter = params.get("query_counter")
        if query_counter is not None and query_counter[0] >= params.get("max_queries", 0):
            return 0.0, num_queries
    return epsilon, num_queries


def _qeba_multilabel_adapted(
    *,
    model: torch.nn.Module,
    sample: np.ndarray,
    device: torch.device,
    clip_max: float,
    clip_min: float,
    constraint: str,
    num_iterations: int,
    gamma: float,
    target_label: np.ndarray | None,
    clean_label: np.ndarray,
    max_num_evals: int,
    init_num_evals: int,
    max_queries: int,
    early_stop_threshold: float | None,
    spatial_factor: float | None = None,
    low_dim_size: int | None = None,
    target_image: np.ndarray | None = None,
    cancel_callback: Callable[[], None] | None = None,
    progress_callback: Callable[[int, float | None], None] | None = None,
) -> tuple[np.ndarray, int]:
    _raise_if_cancelled(cancel_callback)
    sample_tensor = torch.tensor(np.transpose(sample, (2, 0, 1)), device=device).unsqueeze(0).float()
    model_output = model(sample_tensor)
    zero_label = np.asarray(((model_output > 0.5) + 0).detach().cpu()) * 0
    if spatial_factor is not None and float(spatial_factor) > 0:
        low_h = max(1, int(round(sample.shape[0] / float(spatial_factor))))
        low_w = max(1, int(round(sample.shape[1] / float(spatial_factor))))
    else:
        legacy = int(low_dim_size) if low_dim_size else 224
        low_h = max(1, min(legacy, sample.shape[0]))
        low_w = max(1, min(legacy, sample.shape[1]))
    params = {
        "clip_max": clip_max,
        "clip_min": clip_min,
        "shape": sample.shape,
        "shape_low": (low_h, low_w),
        "zero_label": zero_label,
        "clean_label": clean_label,
        "target_label": target_label,
        "target_image": target_image,
        "constraint": constraint,
        "num_iterations": num_iterations,
        "gamma": gamma,
        "d": int(np.prod(sample.shape)),
        "stepsize_search": "geometric_progression",
        "max_num_evals": int(max_num_evals),
        "init_num_evals": init_num_evals,
        "max_queries": max_queries,
        "cancel_callback": cancel_callback,
        "query_counter": [1],
    }
    params["theta"] = params["gamma"] / np.sqrt(params["d"]) if constraint == "l2" else params["gamma"] / params["d"]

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

    perturbed, queries_init, init_found = _hsja_initialize(model=model, sample=sample, params=params, device=device)
    if not init_found:
        report_progress(None)
        return sample.copy(), total_queries()
    if total_queries() >= params["max_queries"]:
        return best_or(perturbed), total_queries()

    perturbed, dist_post_update, queries_bs, is_adv = _hsja_binary_search_batch(
        original_image=sample,
        perturbed_images=np.expand_dims(perturbed, 0),
        model=model,
        params=params,
        device=device,
    )
    if not _as_bool(is_adv):
        return best_or(perturbed), total_queries()

    dist = remember_adversarial(perturbed)
    report_progress(perturbed)
    if _hsja_should_stop_for_distance(best_dist, early_stop_threshold):
        return best_or(perturbed), total_queries()
    if total_queries() >= params["max_queries"]:
        return best_or(perturbed), total_queries()

    with torch.no_grad():
        for iteration in range(params["num_iterations"]):
            _raise_if_cancelled(cancel_callback)
            if total_queries() >= params["max_queries"]:
                break
            params["cur_iter"] = iteration + 1
            delta = _hsja_select_delta(params, dist_post_update)
            num_evals = int(params["init_num_evals"] * np.sqrt(iteration + 1))
            num_evals = min(num_evals, params["max_num_evals"])
            gradf = _qeba_approximate_gradient(
                model=model,
                sample=perturbed,
                num_evals=num_evals,
                delta=delta,
                params=params,
                device=device,
            )
            report_progress(perturbed)
            update = np.sign(gradf) if params["constraint"] == "linf" else gradf
            epsilon, queries_step = _qeba_geometric_progression_for_stepsize(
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
            if not _as_bool(is_adv):
                return best_or(perturbed), total_queries()
            perturbed = perturbed_new
            report_progress(perturbed)

            dist = remember_adversarial(perturbed)
            if _hsja_should_stop_for_distance(best_dist, early_stop_threshold):
                return best_or(perturbed), total_queries()
            if total_queries() >= params["max_queries"]:
                break
    return best_or(perturbed), total_queries()


def _atleast_kdim(x: torch.Tensor, k: int) -> torch.Tensor:
    while x.ndim < k:
        x = x.unsqueeze(-1)
    return x


def _surfree_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(1).norm(dim=1)


_SURFREE_DCT_MAT_CACHE: dict[tuple[int, str, str], torch.Tensor] = {}


def _surfree_dct_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Orthonormal DCT-II matrix (n x n); matmul equals scipy dct norm='ortho'."""
    key = (n, str(device), str(dtype))
    matrix = _SURFREE_DCT_MAT_CACHE.get(key)
    if matrix is None:
        k = torch.arange(n, dtype=torch.float64, device=device)[:, None]
        pos = torch.arange(n, dtype=torch.float64, device=device)[None, :]
        matrix = torch.cos(np.pi / n * (pos + 0.5) * k)
        matrix[0, :] *= np.sqrt(1.0 / n)
        matrix[1:, :] *= np.sqrt(2.0 / n)
        matrix = matrix.to(dtype).contiguous()
        _SURFREE_DCT_MAT_CACHE[key] = matrix
    return matrix


def _surfree_dct(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    return torch.matmul(x, _surfree_dct_matrix(n, x.device, torch.float32).t())


def _surfree_idct(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    return torch.matmul(x, _surfree_dct_matrix(n, x.device, torch.float32))


def _surfree_dct_2d(x: torch.Tensor) -> torch.Tensor:
    x1 = _surfree_dct(x)
    x2 = _surfree_dct(x1.transpose(-1, -2))
    return x2.transpose(-1, -2)


def _surfree_idct_2d(x: torch.Tensor) -> torch.Tensor:
    x1 = _surfree_idct(x)
    x2 = _surfree_idct(x1.transpose(-1, -2))
    return x2.transpose(-1, -2)


def _surfree_zig_zag_mask(frequence_range: tuple[float, float], x: torch.Tensor) -> torch.Tensor:
    """Zig-zag frequency mask keeping the [low, high) band (official SurFree)."""
    mask_side = x.shape[-2:]
    total_component = mask_side[0] * mask_side[1]
    n_coeff_kept = int(total_component * min(1, frequence_range[1]))
    n_coeff_to_start = int(total_component * max(0, frequence_range[0]))
    mask_shape = (x.shape[0], x.shape[1], mask_side[0], mask_side[1])
    mask = torch.zeros(mask_shape)
    s = 0
    while n_coeff_kept > 0:
        for i in range(min(s + 1, mask_shape[2])):
            for j in range(min(s + 1, mask_shape[3])):
                if i + j == s:
                    if n_coeff_to_start > 0:
                        n_coeff_to_start -= 1
                        continue
                    if s % 2:
                        mask[:, :, i, j] = 1
                    else:
                        mask[:, :, j, i] = 1
                    n_coeff_kept -= 1
                    if n_coeff_kept == 0:
                        return mask
        s += 1
    return mask


class _SurFreeBasis:
    """Direction basis for SurFree: official DCT basis by default, random as option."""

    def __init__(
        self,
        originals: torch.Tensor,
        random_noise: str = "normal",
        basis_type: str = "dct",
        beta: float = 0.0,
        frequence_range: tuple[float, float] = (0.0, 0.5),
    ) -> None:
        self.x = originals
        self.random_noise = random_noise
        self.basis_type = basis_type
        self.beta = beta
        if basis_type == "dct":
            mask = _surfree_zig_zag_mask(frequence_range, self.x).to(self.x.device)
            self.dcts = torch.tanh(_surfree_dct_2d(self.x) * mask)

    def get_vector(self, ortho_with: dict[int, torch.Tensor], indexes: list[int]) -> torch.Tensor:
        vectors = torch.zeros_like(self.x)
        for index in indexes:
            if self.basis_type == "dct":
                probs = torch.empty_like(self.x[index]).uniform_(0, 3).long() - 1
                vector = _surfree_idct_2d(self.dcts[index] * probs)
                vector = vector + torch.randn_like(self.x[index]) * self.beta
            elif self.random_noise == "uniform":
                vector = torch.empty_like(self.x[index]).uniform_(0, 1)
            else:
                vector = torch.randn_like(self.x[index])
            if index in ortho_with:
                vector = self._gram_schmidt(vector, ortho_with[index])
            norm = vector.flatten().norm().clamp_min(1e-12)
            vectors[index] = vector / norm
        return vectors

    @staticmethod
    def _gram_schmidt(vector: torch.Tensor, ortho_with: torch.Tensor) -> torch.Tensor:
        repeated = vector.unsqueeze(0).repeat(len(ortho_with), 1, 1, 1)
        coeff = (ortho_with * repeated).flatten(1).sum(1)
        projection = _atleast_kdim(coeff, len(ortho_with.shape)) * ortho_with
        return vector - projection.sum(0)


class _SurFreeMultiLabelAdapted:
    def __init__(
        self,
        *,
        steps: int,
        max_queries: int,
        bs_gamma: float,
        bs_max_iteration: int,
        theta_max: float,
        n_ortho: int,
        rho: float,
        t: int,
        quantification: bool,
        final_line_search: bool,
        cancel_callback: Callable[[], None] | None = None,
    ) -> None:
        self.steps = steps
        self.max_queries = max_queries
        self.bs_gamma = bs_gamma
        self.bs_max_iteration = bs_max_iteration
        self.theta_max_value = theta_max
        self.n_ortho = n_ortho
        self.rho = rho
        self.t = t
        self.quantification = quantification
        self.final_line_search = final_line_search
        self.cancel_callback = cancel_callback
        self.directions_ortho: dict[int, torch.Tensor] = {}

    def _raise_if_cancelled(self) -> None:
        _raise_if_cancelled(self.cancel_callback)

    @staticmethod
    def _quantify(x: torch.Tensor) -> torch.Tensor:
        return (x * 255).round() / 255

    def attack(
        self,
        *,
        model: torch.nn.Module,
        original: torch.Tensor,
        target_label: torch.Tensor | None,
        clean_label: torch.Tensor,
        starting_points: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        self._raise_if_cancelled()
        self.model = model
        self.x = original
        self.target_label = target_label
        self.clean_label = clean_label
        self.nqueries = torch.zeros(len(original), device=original.device)
        self.images_finished = torch.zeros(len(original), dtype=torch.bool, device=original.device)
        self.theta_max = torch.ones(len(original), device=original.device) * self.theta_max_value
        if starting_points is None:
            self.best_advs = self._get_init_with_noise()
        else:
            self.best_advs = starting_points.to(device=original.device, dtype=original.dtype)
        already_adv = self._is_success(original)
        self.images_finished = already_adv
        self.best_advs = torch.where(_atleast_kdim(self.images_finished, len(original.shape)), original, self.best_advs)
        self.best_advs = self._binary_search(self.best_advs, boost=True)
        first_direction = self.best_advs - self.x
        self.directions_ortho = {
            i: direction.unsqueeze(0) / direction.flatten().norm().clamp_min(1e-12)
            for i, direction in enumerate(first_direction)
        }
        self.basis = _SurFreeBasis(self.x)

        for _ in range(self.steps):
            self._raise_if_cancelled()
            candidates = self._get_candidates().transpose(1, 0)
            best_candidates = torch.zeros_like(self.best_advs)
            for index, x_orig in enumerate(self.x):
                self._raise_if_cancelled()
                repeated = x_orig.unsqueeze(0).repeat(len(candidates[index]), 1, 1, 1)
                best_index = _surfree_distance(repeated, candidates[index]).argmax()
                best_candidates[index] = candidates[index][best_index]
            improved = _surfree_distance(best_candidates, self.x) < _surfree_distance(self.best_advs, self.x)
            self.best_advs = torch.where(
                _atleast_kdim(improved * self.images_finished.logical_not(), len(best_candidates.shape)),
                best_candidates,
                self.best_advs,
            )
            if self.images_finished.all():
                break

        if self.final_line_search:
            self.best_advs = self._binary_search(self.best_advs, boost=True)
        if self.quantification:
            self.best_advs = self._quantify(self.best_advs)
        return self.best_advs, [int(value) for value in self.nqueries.detach().cpu().tolist()]

    def _is_success(self, inputs: torch.Tensor, sample_indices: list[int] | None = None) -> torch.Tensor:
        self._raise_if_cancelled()
        with torch.no_grad():
            predictions = (self.model(inputs) >= 0.5).to(dtype=torch.int64)
        self._raise_if_cancelled()
        if sample_indices is None:
            clean_label = self.clean_label
            target_label = self.target_label
        else:
            index_tensor = torch.as_tensor(sample_indices, device=predictions.device, dtype=torch.long)
            clean_label = self.clean_label.index_select(0, index_tensor)
            target_label = self.target_label.index_select(0, index_tensor) if self.target_label is not None else None
        if self.target_label is None:
            return predictions.ne(clean_label.to(predictions.device, dtype=predictions.dtype)).any(dim=1)
        return predictions.eq(target_label.to(predictions.device, dtype=predictions.dtype)).all(dim=1)

    def _is_adversarial(self, perturbed: torch.Tensor) -> torch.Tensor:
        self._raise_if_cancelled()
        if self.quantification:
            perturbed = self._quantify(perturbed)
        is_adv = self._is_success(perturbed)
        for index, sample in enumerate(perturbed):
            self._raise_if_cancelled()
            if not (sample == 0).all() and not bool(self.images_finished[index].item()):
                self.nqueries[index] += 1
        self.images_finished = self.nqueries > self.max_queries
        return is_adv

    def _get_init_with_noise(self) -> torch.Tensor:
        init_adv = torch.zeros_like(self.x)
        for index, sample in enumerate(self.x):
            self._raise_if_cancelled()
            found = False
            noise = torch.rand_like(sample)
            for _ in range(200):
                self._raise_if_cancelled()
                noise = torch.rand_like(sample)
                blended = 0.2 * sample + 0.8 * noise
                if bool(self._is_success(blended.unsqueeze(0), sample_indices=[index])[0].item()):
                    found = True
                    break
            if not found:
                init_adv[index] = sample
                continue
            low, high = 0.0, 1.0
            best_adv = blended
            for _ in range(10):
                self._raise_if_cancelled()
                mid = (low + high) / 2
                candidate = (1 - mid) * sample + mid * noise
                if bool(self._is_success(candidate.unsqueeze(0), sample_indices=[index])[0].item()):
                    high = mid
                    best_adv = candidate
                else:
                    low = mid
            init_adv[index] = best_adv
        return init_adv

    def _get_candidates(self) -> torch.Tensor:
        epsilon = torch.zeros(len(self.x), device=self.x.device)
        direction_2 = torch.zeros_like(self.x)
        iteration = 0
        while (epsilon == 0).any() and iteration < 50:
            self._raise_if_cancelled()
            iteration += 1
            epsilon = torch.where(self.images_finished, torch.ones_like(epsilon), epsilon)
            indexes = [index for index, eps in enumerate(epsilon) if float(eps.item()) == 0.0]
            if not indexes:
                break
            new_directions = self.basis.get_vector(self.directions_ortho, indexes=indexes)
            direction_2 = torch.where(_atleast_kdim(epsilon == 0, len(direction_2.shape)), new_directions, direction_2)
            for index, eps_i in enumerate(epsilon):
                self._raise_if_cancelled()
                if float(eps_i.item()) == 0.0:
                    self.directions_ortho[index] = torch.cat(
                        (
                            self.directions_ortho[index][:1],
                            self.directions_ortho[index][1 - self.n_ortho :],
                            direction_2[index].unsqueeze(0),
                        ),
                        dim=0,
                    )
            evolution = self._get_evolution_function(direction_2)
            new_epsilons = self._get_best_theta(evolution, epsilon == 0)
            self.theta_max = torch.where(new_epsilons == 0, self.theta_max * self.rho, self.theta_max)
            self.theta_max = torch.where((new_epsilons != 0) * (epsilon == 0), self.theta_max / self.rho, self.theta_max)
            epsilon = torch.where((new_epsilons != 0) * (epsilon == 0), new_epsilons, epsilon)

        evolution = self._get_evolution_function(direction_2)
        epsilon = self._alpha_binary_search(evolution, epsilon)
        epsilon = epsilon.unsqueeze(0)
        return torch.cat([evolution(eps).unsqueeze(0) for eps in epsilon], dim=0)

    def _get_evolution_function(self, direction_2: torch.Tensor):
        distances = (self.best_advs - self.x).flatten(1).norm(dim=1, keepdim=True).clamp_min(1e-12)
        direction_1 = ((self.best_advs - self.x).flatten(1) / distances).reshape(self.x.shape)
        return lambda theta: (self.x + self._circular_step(direction_1, direction_2, distances, theta)).clip(0, 1)

    @staticmethod
    def _circular_step(dir1: torch.Tensor, dir2: torch.Tensor, radius: torch.Tensor, degree: torch.Tensor) -> torch.Tensor:
        degree = _atleast_kdim(degree, len(dir1.shape))
        radius = _atleast_kdim(radius, len(dir1.shape))
        results = torch.cos(degree * np.pi / 180) * dir1 + torch.sin(degree * np.pi / 180) * dir2
        return results * radius * torch.cos(degree * np.pi / 180)

    def _get_best_theta(self, evolution, mask: torch.Tensor) -> torch.Tensor:
        coefficients = torch.zeros(2 * self.t, device=self.x.device)
        for index in range(self.t):
            self._raise_if_cancelled()
            coefficients[2 * index] = 1 - (index / self.t)
            coefficients[2 * index + 1] = -coefficients[2 * index]
        best_params = torch.zeros_like(self.theta_max)
        for coeff in coefficients:
            self._raise_if_cancelled()
            params = coeff * self.theta_max
            evolved = evolution(params)
            candidates = torch.where(
                _atleast_kdim((best_params == 0) * mask, len(self.x.shape)),
                evolved,
                torch.zeros_like(self.x),
            )
            is_advs = self._is_adversarial(candidates)
            best_params = torch.where((best_params == 0) * mask * is_advs, params, best_params)
            if (best_params != 0).all():
                break
        return best_params

    def _alpha_binary_search(self, evolution, lower: torch.Tensor) -> torch.Tensor:
        mask = self.images_finished.logical_not()

        def get_alpha(theta: torch.Tensor) -> torch.Tensor:
            return 1 - torch.cos(theta * np.pi / 180)

        lower = torch.where(mask, lower, torch.zeros_like(lower))
        check_opposite = lower > 0
        upper = torch.where(
            torch.logical_and(abs(lower) != self.theta_max, mask),
            lower + torch.sign(lower) * self.theta_max / self.t,
            torch.zeros_like(lower),
        )
        mask_upper = torch.logical_and(upper == 0, mask)
        max_angle = torch.ones_like(lower) * 180
        iteration = 0
        while mask_upper.any() and iteration < 20:
            self._raise_if_cancelled()
            iteration += 1
            new_upper = lower + torch.sign(lower) * self.theta_max / self.t
            new_upper = torch.where(new_upper < max_angle, new_upper, max_angle)
            evolved = evolution(new_upper)
            candidates = torch.where(_atleast_kdim(mask_upper, len(self.x.shape)), evolved, torch.zeros_like(self.x))
            is_advs = self._is_adversarial(candidates)
            lower = torch.where(torch.logical_and(mask_upper, is_advs), new_upper, lower)
            upper = torch.where(torch.logical_and(mask_upper, is_advs.logical_not()), new_upper, upper)
            mask_upper = mask_upper * is_advs * self.images_finished.logical_not()

        lower = torch.where(self.images_finished, torch.zeros_like(lower), lower)
        upper = torch.where(self.images_finished, torch.zeros_like(upper), upper)
        step = 0
        over_gamma = abs(get_alpha(upper) - get_alpha(lower)) > self.bs_gamma
        while step < self.bs_max_iteration and over_gamma.any():
            self._raise_if_cancelled()
            mid_bound = (upper + lower) / 2
            mid = torch.where(
                _atleast_kdim(torch.logical_and(mid_bound != 0, over_gamma), len(self.x.shape)),
                evolution(mid_bound),
                torch.zeros_like(self.x),
            )
            is_adv = self._is_adversarial(mid)
            mid_opp = torch.where(
                _atleast_kdim(torch.logical_and(check_opposite, over_gamma), len(mid.shape)),
                evolution(-mid_bound),
                torch.zeros_like(mid),
            )
            is_adv_opp = self._is_adversarial(mid_opp)
            lower = torch.where(mask * over_gamma * is_adv, mid_bound, lower)
            lower = torch.where(mask * over_gamma * is_adv.logical_not() * check_opposite * is_adv_opp, -mid_bound, lower)
            upper = torch.where(mask * over_gamma * is_adv.logical_not() * check_opposite * is_adv_opp, -upper, upper)
            upper = torch.where(mask * over_gamma * (abs(lower) != abs(mid_bound)), mid_bound, upper)
            check_opposite = mask * over_gamma * check_opposite * is_adv_opp * (lower > 0)
            over_gamma = abs(get_alpha(upper) - get_alpha(lower)) > self.bs_gamma
            step += 1
        return lower

    def _binary_search(self, perturbed: torch.Tensor, boost: bool = False) -> torch.Tensor:
        highs = torch.ones(len(perturbed), device=perturbed.device)
        dim = np.prod(perturbed.shape[1:])
        thresholds = self.bs_gamma / (dim * math.sqrt(dim))
        lows = torch.zeros_like(highs)
        mask = _atleast_kdim(self.images_finished, len(perturbed.shape))
        if boost:
            boost_vec = torch.where(mask, torch.zeros_like(perturbed), 0.2 * self.x + 0.8 * perturbed)
            is_advs = _atleast_kdim(self._is_adversarial(boost_vec), len(self.x.shape))
            originals = torch.where(is_advs.logical_not(), boost_vec, self.x)
            perturbed = torch.where(is_advs, boost_vec, perturbed)
        else:
            originals = self.x
        iteration = 0
        while torch.any(highs - lows > thresholds) and iteration < self.bs_max_iteration:
            self._raise_if_cancelled()
            iteration += 1
            mids = (lows + highs) / 2
            epsilon = _atleast_kdim(mids, len(originals.shape))
            mid_perturbed = torch.where(mask, torch.zeros_like(perturbed), (1.0 - epsilon) * originals + epsilon * perturbed)
            is_adv = self._is_adversarial(mid_perturbed)
            highs = torch.where(is_adv, mids, highs)
            lows = torch.where(is_adv, lows, mids)
        epsilon = _atleast_kdim(highs, len(originals.shape))
        return torch.where(mask, perturbed, (1.0 - epsilon) * originals + epsilon * perturbed)


class _PerSampleAdditionalBlackBoxAttack(ReferenceEquivalentBlackBoxAttack):
    reference_path = ""
    adaptation_note = ""

    def _run_one(
        self,
        *,
        original: torch.Tensor,
        model: torch.nn.Module,
        request: AttackRequest,
        target_label: np.ndarray | None,
        clean_label: np.ndarray,
        progress_callback: Callable[[int, float | None], None] | None = None,
    ) -> tuple[torch.Tensor, int]:
        raise NotImplementedError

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
        distance_success_mask: list[bool] = []
        distance_threshold = self._configured_distance_threshold(request)
        schema_default = getattr(self, "parameter_schema", {}).get("max_queries", {}).get("default", 3000)
        max_queries = _int_param(request, "max_queries", int(schema_default), 1)
        batch_size = int(original.shape[0])
        batch_query_budget = max_queries * max(batch_size, 1)
        for sample_index in range(int(original.shape[0])):
            self._raise_if_cancelled()
            target, clean = _target_and_clean(
                self,
                target_labels=target_labels,
                clean_predictions=clean_predictions,
                sample_index=sample_index,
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

            adv, queries = self._run_one(
                original=original[sample_index : sample_index + 1].detach(),
                model=probability_model,
                request=request,
                target_label=target,
                clean_label=clean,
                progress_callback=report_query_progress,
            )
            adv_inputs[sample_index] = self._clamp(adv.detach().to(original.device, dtype=original.dtype))
            distance = float(
                self._distance_for_norm(
                    original[sample_index : sample_index + 1],
                    adv_inputs[sample_index : sample_index + 1],
                    request.norm,
                )[0].item()
            )
            distance_values.append(distance)
            if distance_threshold is not None:
                distance_success_mask.append(bool(distance <= distance_threshold))
            query_counts.append(min(int(queries), max_queries))
        losses = self._report_final(
            reporter=reporter,
            original=original,
            adv_inputs=adv_inputs,
            query_counts=query_counts,
        )
        metadata = {
            "attack_category": self.category,
            "attack_setting": self.attack_setting,
            "reference": self.reference_path,
            "queries": query_counts,
            "distance_values": distance_values,
            "distance_threshold": distance_threshold,
            "adaptation": self.adaptation_note,
        }
        if distance_threshold is not None:
            metadata["distance_success_mask"] = distance_success_mask
        return AttackArtifacts(
            adv_examples=adv_inputs,
            losses=losses,
            metadata=metadata,
        )


@register_attack("mlae_sba")
class MLAESBAAttack(_PerSampleAdditionalBlackBoxAttack):
    """MLAE SimBA coordinate search adapted from the reference implementation."""

    name = "mlae_sba"
    reference_path = "black_adversarial_attack/mlae_sba.py"
    adaptation_note = "device/io wrappers; SimBA coordinate permutation, two-sided probing, loss and stopping logic preserved"
    supported_norms = [LINF]
    parameter_schema: dict[str, Any] = {
        "epsilon": {"type": "float", "default": 0.3, "min": 0},
        "max_queries": {"type": "int", "default": 10000, "min": 1},
        "simba_seed": {"type": "int", "default": 123, "min": 0},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _int_param(request, "simba_seed", 123, 0)

    def _run_one(
        self,
        *,
        original: torch.Tensor,
        model: torch.nn.Module,
        request: AttackRequest,
        target_label: np.ndarray | None,
        clean_label: np.ndarray,
        progress_callback: Callable[[int, float | None], None] | None = None,
    ) -> tuple[torch.Tensor, int]:
        raw_max_changes = request.extra_params.get("max_changes")
        return _simba_single(
            model=model,
            image=original,
            target_label=target_label,
            clean_label=clean_label,
            max_queries=_int_param(request, "max_queries", 10000, 1),
            epsilon=float(request.epsilon),
            max_changes=None if raw_max_changes in (None, "") else int(raw_max_changes),
            seed=_int_param(request, "simba_seed", 123, 0),
            cancel_callback=self._raise_if_cancelled,
            progress_callback=progress_callback,
        )


@register_attack("mlae_sq")
class MLAESquareAttack(_PerSampleAdditionalBlackBoxAttack):
    """MLAE Square Attack adapted from the reference Linf implementation."""

    name = "mlae_sq"
    reference_path = "black_adversarial_attack/mlae_sq.py"
    adaptation_note = "device/io wrappers; Linf square initialization, p schedule, patch resampling and loss updates preserved"
    supported_norms = [LINF]
    parameter_schema: dict[str, Any] = {
        "epsilon": {"type": "float", "default": 0.05, "min": 0},
        "max_queries": {"type": "int", "default": 10000, "min": 1},
        "p_init": {"type": "float", "default": 0.05, "min": 0},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _float_param(request, "p_init", 0.05, 0.0)

    def _run_one(
        self,
        *,
        original: torch.Tensor,
        model: torch.nn.Module,
        request: AttackRequest,
        target_label: np.ndarray | None,
        clean_label: np.ndarray,
        progress_callback: Callable[[int, float | None], None] | None = None,
    ) -> tuple[torch.Tensor, int]:
        return _square_attack_linf(
            model=model,
            image=original,
            target_label=target_label,
            clean_label=clean_label,
            epsilon=float(request.epsilon),
            max_queries=_int_param(request, "max_queries", 10000, 1),
            p_init=_float_param(request, "p_init", 0.05, 0.0),
            cancel_callback=self._raise_if_cancelled,
            progress_callback=progress_callback,
        )


@register_attack("mlae_zoo")
class MLAEZOOAttack(_PerSampleAdditionalBlackBoxAttack):
    """MLAE ZOO coordinate-ADAM L2 attack adapted from the reference implementation."""

    name = "mlae_zoo"
    reference_path = "black_adversarial_attack/mlae_zoo.py"
    adaptation_note = "device/io wrappers; coordinate finite differences, ADAM update and target loss preserved"
    supported_norms = [L2]
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 3000, "min": 1},
        "max_iters": {"type": "int", "default": 1000, "min": 1},
        "grad_estimator_batch_size": {"type": "int", "default": 50, "min": 1},
        "learning_rate": {"type": "float", "default": 1.0, "min": 0},
        "initial_const": {"type": "float", "default": 1.0, "min": 0},
        "zoo_finite_diff": {"type": "float", "default": 0.5, "min": 0},
        "zoo_query_batch_size": {"type": "int", "default": 8, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _int_param(request, "grad_estimator_batch_size", 50, 1)
        _int_param(request, "zoo_query_batch_size", 8, 1)
        _float_param(request, "learning_rate", 1.0, 0.0)
        _float_param(request, "initial_const", 1.0, 0.0)
        _float_param(request, "zoo_finite_diff", 0.5, 0.0)

    def _run_one(
        self,
        *,
        original: torch.Tensor,
        model: torch.nn.Module,
        request: AttackRequest,
        target_label: np.ndarray | None,
        clean_label: np.ndarray,
        progress_callback: Callable[[int, float | None], None] | None = None,
    ) -> tuple[torch.Tensor, int]:
        return _zoo_l2_attack(
            model=model,
            image=original,
            target_label=target_label,
            clean_label=clean_label,
            max_queries=_int_param(request, "max_queries", 3000, 1),
            max_iters=int(request.max_iters),
            batch_size=_int_param(request, "grad_estimator_batch_size", 50, 1),
            query_batch_size=_int_param(request, "zoo_query_batch_size", 8, 1),
            const=_float_param(request, "initial_const", 1.0, 0.0),
            step_size=_float_param(request, "learning_rate", 1.0, 0.0),
            finite_diff=_float_param(request, "zoo_finite_diff", 0.5, 0.0),
            cancel_callback=self._raise_if_cancelled,
            progress_callback=progress_callback,
        )


@register_attack("qeba")
class QEBAAttack(_PerSampleAdditionalBlackBoxAttack):
    """QEBA low-dimensional subspace variant of HSJA."""

    name = "qeba"
    reference_path = "black_adversarial_attack/qeba_multilabel.py"
    adaptation_note = "device/io wrappers; HSJA boundary loop with QEBA low-dimensional interpolation gradient preserved"
    supported_norms = [L2, LINF]
    supported_target_strategies = ["hide_single", "hide_all"]
    target_strategy_dataset_limits = {"hide_single": list(HIDE_SINGLE_DATASETS)}
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 3000, "min": 1},
        "early_stop_threshold": {"type": "float", "default": None, "min": 0, "nullable": True, "required": True},
        "init_num_evals": {"type": "int", "default": 100, "min": 1},
        "max_num_evals": {"type": "int", "default": 10000, "min": 1},
        "search_gamma": {"type": "float", "default": 0.01, "min": 0},
        "spatial_factor": {"type": "float", "default": 4.0, "min": 0},
        "init_max_queries": {"type": "int", "default": 200, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _resolve_early_stop_threshold(request)
        _int_param(request, "init_num_evals", 100, 1)
        _int_param(request, "max_num_evals", 10000, 1)
        _float_param(request, "search_gamma", 0.01, 0.0)
        spatial_factor = _float_param(request, "spatial_factor", 4.0, 0.0)
        if spatial_factor <= 0:
            raise ValidationError("spatial_factor 必须大于 0。")
        _int_param(request, "init_max_queries", 200, 1)
        _validate_label_only_strategy(request)

    def _run_one(
        self,
        *,
        original: torch.Tensor,
        model: torch.nn.Module,
        request: AttackRequest,
        target_label: np.ndarray | None,
        clean_label: np.ndarray,
        progress_callback: Callable[[int, float | None], None] | None = None,
    ) -> tuple[torch.Tensor, int]:
        legacy_low_dim = request.extra_params.get("low_dim_size")
        spatial_factor_raw = request.extra_params.get("spatial_factor")
        spatial_factor = None if spatial_factor_raw in (None, "") else float(spatial_factor_raw)
        if spatial_factor is None and legacy_low_dim in (None, ""):
            spatial_factor = 4.0
        init_adv, init_queries, init_mode = resolve_initial_adversarial(
            request=request,
            probability_model=model,
            device=original.device,
            sample_chw=original.squeeze(0).detach().cpu().numpy(),
            target_bin=target_label,
            label_names=list(OBJECT_CATEGORIES),
            cancel_check=self._raise_if_cancelled,
            max_queries=_int_param(request, "init_max_queries", 200, 1),
        )
        if init_mode == "failed":
            return original.detach().clone(), 0  # 初始化查询不计入最终查询次数
        total_budget = _int_param(request, "max_queries", 3000, 1)
        try:
            perturbed, queries = _qeba_multilabel_adapted(
                model=model,
                sample=self._to_hwc_numpy(original.squeeze(0)),
                device=original.device,
                clip_max=float(request.clip_bounds[1]),
                clip_min=float(request.clip_bounds[0]),
                constraint=_constraint_from_norm(request.norm),
                num_iterations=int(request.max_iters),
                gamma=_float_param(request, "search_gamma", 0.01, 0.0),
                target_label=target_label,
                clean_label=clean_label,
                max_num_evals=_int_param(request, "max_num_evals", 10000, 1),
                init_num_evals=_int_param(request, "init_num_evals", 100, 1),
                # 初始化查询（YOLO/随机扰动验证）不计入最终查询次数，
                # 攻击阶段独立使用完整查询预算。
                max_queries=total_budget,
                early_stop_threshold=_resolve_early_stop_threshold(request),
                spatial_factor=spatial_factor,
                low_dim_size=None if legacy_low_dim in (None, "") else int(legacy_low_dim),
                target_image=np.transpose(init_adv, (1, 2, 0)) if init_adv is not None else None,
                cancel_callback=self._raise_if_cancelled,
                progress_callback=progress_callback,
            )
        except _QueryBudgetExhausted:
            # 预算耗尽：返回初始化阶段得到的对抗样本（上一次有效结果）。
            if init_adv is not None:
                return self._from_hwc_numpy(
                    np.transpose(init_adv, (1, 2, 0)), reference=original.squeeze(0)
                ), total_budget
            return original.detach().clone(), total_budget
        # 上报查询次数仅统计攻击阶段对受测模型的查询（初始化不计入）。
        return self._from_hwc_numpy(perturbed, reference=original.squeeze(0)), min(int(queries), total_budget)


@register_attack("surfree")
class SurFreeAttack(ReferenceEquivalentBlackBoxAttack):
    """SurFree geometric hard-label attack adapted from the reference implementation."""

    name = "surfree"
    reference_path = "black_adversarial_attack/surfree_multilabel.py"
    supported_norms = [L2]
    supported_target_strategies = ["hide_single", "hide_all"]
    target_strategy_dataset_limits = {"hide_single": list(HIDE_SINGLE_DATASETS)}
    parameter_schema: dict[str, Any] = {
        "max_queries": {"type": "int", "default": 300, "min": 1},
        "max_iters": {"type": "int", "default": 100, "min": 1},
        "surfree_bs_gamma": {"type": "float", "default": 0.01, "min": 0},
        "surfree_bs_max_iteration": {"type": "int", "default": 10, "min": 1},
        "surfree_theta_max": {"type": "float", "default": 30.0, "min": 0},
        "surfree_n_ortho": {"type": "int", "default": 100, "min": 1},
        "surfree_rho": {"type": "float", "default": 0.98, "min": 0},
        "surfree_t": {"type": "int", "default": 1, "min": 1},
        "init_max_queries": {"type": "int", "default": 200, "min": 1},
    }

    def validate_params(self, request: AttackRequest) -> None:
        super().validate_params(request)
        _float_param(request, "surfree_bs_gamma", 0.01, 0.0)
        _int_param(request, "surfree_bs_max_iteration", 10, 1)
        _float_param(request, "surfree_theta_max", 30.0, 0.0)
        _int_param(request, "surfree_n_ortho", 100, 1)
        rho = _float_param(request, "surfree_rho", 0.98, 0.0)
        if rho > 1.0:
            raise ValidationError("surfree_rho 必须小于或等于 1。")
        _int_param(request, "surfree_t", 1, 1)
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
        init_modes: list[str] = []
        init_query_counts: list[int] = []
        init_query_budget = _int_param(request, "init_max_queries", 200, 1)
        per_sample_inits: list[torch.Tensor | None] = []
        for sample_index in range(int(original.shape[0])):
            target_np = (
                target_labels[sample_index : sample_index + 1].detach().cpu().numpy()
                if target_labels is not None
                else None
            )
            init_adv, init_queries, init_mode = resolve_initial_adversarial(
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
            per_sample_inits.append(
                torch.as_tensor(init_adv, device=original.device, dtype=original.dtype)
                if init_adv is not None
                else None
            )
        # 预算内未能生成初始对抗样本的样本直接判失败，不参与后续攻击
        ok_indices = [index for index, mode in enumerate(init_modes) if mode != "failed"]
        starting_points = None
        ok_inits = [per_sample_inits[index] for index in ok_indices]
        if ok_inits and all(init is not None for init in ok_inits):
            starting_points = torch.stack([init for init in ok_inits if init is not None], dim=0)
        attacker = _SurFreeMultiLabelAdapted(
            steps=int(request.max_iters),
            max_queries=_int_param(request, "max_queries", 300, 1),
            bs_gamma=_float_param(request, "surfree_bs_gamma", 0.01, 0.0),
            bs_max_iteration=_int_param(request, "surfree_bs_max_iteration", 10, 1),
            theta_max=_float_param(request, "surfree_theta_max", 30.0, 0.0),
            n_ortho=_int_param(request, "surfree_n_ortho", 100, 1),
            rho=_float_param(request, "surfree_rho", 0.98, 0.0),
            t=_int_param(request, "surfree_t", 1, 1),
            quantification=True,
            final_line_search=True,
            cancel_callback=self._raise_if_cancelled,
        )
        if ok_indices:
            index_tensor = torch.as_tensor(ok_indices, device=original.device, dtype=torch.long)
            sub_adv, sub_queries = attacker.attack(
                model=probability_model,
                original=original.detach().index_select(0, index_tensor),
                target_label=target_labels.index_select(0, index_tensor) if target_labels is not None else None,
                clean_label=clean_predictions.index_select(0, index_tensor),
                starting_points=starting_points,
            )
        else:
            sub_adv = original.detach().clone()
            sub_queries = []
        adv_inputs = original.detach().clone()
        adv_inputs[torch.as_tensor(ok_indices, device=original.device, dtype=torch.long)] = sub_adv
        query_counts = [0] * int(original.shape[0])
        for position, index in enumerate(ok_indices):
            query_counts[index] = int(sub_queries[position]) if position < len(sub_queries) else 0
        query_counts = [
            int(queries) + (init_query_counts[index] if index < len(init_query_counts) else 0)
            for index, queries in enumerate(query_counts)
        ]
        adv_inputs = self._clamp(adv_inputs.to(original.device, dtype=original.dtype))
        distance_values = [
            float(value)
            for value in self._distance_for_norm(original, adv_inputs, request.norm).detach().cpu().tolist()
        ]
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
                "reference": self.reference_path,
                "queries": query_counts,
                "distance_values": distance_values,
                "init_modes": init_modes,
                "init_queries": init_query_counts,
                "adaptation": "device/io wrappers; SurFree circular evolution, alpha search, boundary search and query accounting preserved",
            },
        )
