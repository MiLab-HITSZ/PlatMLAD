"""MLA-LP (Multi-Label Attack via Linear Programming).

Adapted from the reference implementation `attacks/mla_lp.py` (zhounan, 2019;
shipped with the 2023ZhangML-NCEn repository). The attack linearises the
per-label log-loss around the current adversarial point (per-label Jacobian
via backprop) and solves a linear program for the smallest (L1) perturbation
that pushes every label loss to a target-confidence threshold:

    min  sum(z)
    s.t. J r <= delta_loss
         -z <= r <= z,  r in [-1, 1],  z in [0, 1]

Differences from the reference:
  - The reference solves the LP with MOSEK (commercial licence). Here the
    same LP is solved with scipy/HiGHS; MOSEK is used automatically when the
    package is installed.
  - The reference assumes the model outputs probabilities; system models
    output logits, so sigmoid is applied before the loss.
  - The reference adaptive-threshold rule is written for hide-labels only
    (A_m mask); it is generalised symmetrically to show-labels.
  - Samples are processed sequentially instead of via multiprocessing.Pool.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy import sparse
from scipy.optimize import linprog

from adv_lib.core.constants import LINF, OPTIMIZATION, TARGETED, WHITE_BOX
from adv_lib.core.exceptions import ValidationError
from adv_lib.core.types import AttackArtifacts
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.attacks.base import BaseAttack
from adv_lib.library.attacks.registry import register_attack
from adv_lib.library.utils.losses import resolve_target_labels
from adv_lib.schemas.attack_request import AttackRequest

try:  # pragma: no cover - optional commercial solver
    import mosek  # type: ignore
except ImportError:  # pragma: no cover
    mosek = None


def _mosek_usable() -> bool:
    """True only when MOSEK is installed AND a valid license is present."""
    if mosek is None:
        return False
    try:
        with mosek.Env() as env:
            task = mosek.Task(env, 0, 0)
            task.appendvars(1)
            task.appendcons(1)
            task.putcj(0, 1.0)
            task.putconbound(0, mosek.boundkey.lo, 1.0, 0.0)
            task.putvarbound(0, mosek.boundkey.ra, -1.0, 1.0)
            task.putaij(0, 0, 1.0)
            task.putobjsense(mosek.objsense.minimize)
            task.optimize()
        return True
    except Exception:
        return False


_MOSEK_OK = _mosek_usable()


def _label_loss_jacobian(
    model: torch.nn.Module,
    x: torch.Tensor,
    y_target: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-label Jacobian of the log-loss w.r.t. the input.

    Returns (jac, probs) with jac shape (num_labels, d) and probs shape
    (num_labels,). Mirrors the reference `get_jacobian_loss` but works on
    sigmoid probabilities computed from system logits.
    """
    x = x.detach().clone().requires_grad_(True)
    probs = torch.sigmoid(model(x)).clamp(1e-6, 1.0 - 1e-6)
    loss = -(y_target * torch.log(probs) + (1.0 - y_target) * torch.log(1.0 - probs))
    num_labels = loss.shape[1]
    jac = []
    for label in range(num_labels):
        grad = torch.autograd.grad(
            loss[0, label],
            x,
            retain_graph=label < num_labels - 1,
        )[0]
        jac.append(grad.detach().flatten().cpu().numpy())
    return np.asarray(jac, dtype=np.float64), probs[0].detach().cpu().numpy()


def _solve_lp_mosek(jac: np.ndarray, delta_loss: np.ndarray, box: float) -> np.ndarray:
    """Solve the MLA-LP program with MOSEK (reference solver)."""
    num_labels, d = jac.shape
    result = np.zeros(d)
    with mosek.Env() as env:
        task = mosek.Task(env, 0, 0)
        try:  # removed in MOSEK 10+
            task.putintparam(mosek.iparam.intpnt_multi_thread, mosek.onoffkey.off)
        except Exception:
            pass
        bkx = [mosek.boundkey.ra for _ in range(d)] + [mosek.boundkey.lo]
        blx = [-box for _ in range(d)] + [0.0]
        bux = [box for _ in range(d)] + [box]
        rows = num_labels
        bkc = [mosek.boundkey.up for _ in range(rows + d * 2)]
        blc = [-0.0 for _ in range(rows + d * 2)]
        buc = delta_loss.tolist() + [0.0 for _ in range(d * 2)]
        zeros_to_rows = np.tile(np.arange(rows).reshape(1, -1), (d, 1))
        rows_to_rows_add_d = np.arange(start=rows, stop=rows + d * 2, step=2).reshape(-1, 1)
        rows_add1_to_rows_add_d = (rows_to_rows_add_d + 1).reshape(-1, 1)
        asub = np.c_[zeros_to_rows, rows_to_rows_add_d, rows_add1_to_rows_add_d].tolist()
        aval = np.c_[jac.T, np.ones(d).reshape(-1, 1), -np.ones(d).reshape(-1, 1)].tolist()
        asub.extend([[i for i in range(rows, rows + d * 2)]])
        aval.extend([[-1 for _ in range(rows, rows + d * 2)]])
        c = [0.0 for _ in range(d)] + [1]
        task.appendcons(len(bkc))
        task.appendvars(len(bkx))
        for j in range(len(bkx)):
            task.putcj(j, c[j])
            task.putvarbound(j, bkx[j], blx[j], bux[j])
            task.putacol(j, asub[j], aval[j])
        for j in range(len(bkc)):
            task.putconbound(j, bkc[j], blc[j], buc[j])
        task.putobjsense(mosek.objsense.minimize)
        try:
            task.putintparam(mosek.iparam.optimizer, mosek.optimizertype.intpnt)
            task.putintparam(mosek.iparam.intpnt_basis, mosek.basindtype.never)
        except Exception:
            pass  # MOSEK 10+ picks the interior-point LP optimizer automatically
        task.optimize()
        solsta = task.getsolsta(mosek.soltype.itr)
        if solsta == mosek.solsta.optimal:
            xx = [0.0] * len(bkx)
            task.getxx(mosek.soltype.itr, xx)
            result = np.asarray(xx)[:-1]
    return result


def _solve_lp_scipy(
    jac: np.ndarray,
    delta_loss: np.ndarray,
    box: float,
    time_limit: float | None,
) -> np.ndarray:
    """Solve the MLA-LP program with scipy/HiGHS (free MOSEK replacement)."""
    num_labels, d = jac.shape
    c = np.concatenate([np.zeros(d), np.ones(d)])
    a_ub = sparse.vstack(
        [
            sparse.hstack([sparse.csr_matrix(jac), sparse.csr_matrix((num_labels, d))]),
            sparse.hstack([sparse.identity(d, format="csr"), -sparse.identity(d, format="csr")]),
            sparse.hstack([-sparse.identity(d, format="csr"), -sparse.identity(d, format="csr")]),
        ]
    ).tocsr()
    b_ub = np.concatenate([delta_loss, np.zeros(2 * d)])
    lb = np.concatenate([-box * np.ones(d), np.zeros(d)])
    ub = np.concatenate([box * np.ones(d), box * np.ones(d)])
    options: dict[str, Any] = {}
    if time_limit is not None and time_limit > 0:
        options["time_limit"] = float(time_limit)
    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=np.column_stack([lb, ub]),
        method="highs-ipm",
        options=options,
    )
    if res.status == 0 and res.x is not None:
        return np.asarray(res.x[:d], dtype=np.float64)
    # Interior point may struggle on degenerate programs; retry with the
    # HiGHS default (dual simplex) before giving up.
    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=np.column_stack([lb, ub]),
        method="highs",
        options=options,
    )
    if res.status == 0 and res.x is not None:
        return np.asarray(res.x[:d], dtype=np.float64)
    return np.zeros(d)


def _predict_probs(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(x))[0].detach().cpu().numpy()


@register_attack("mla_lp")
class MLALPAttack(BaseAttack):
    """Targeted multi-label LP attack (white-box, Jacobian + linear program)."""

    name = "mla_lp"
    category = OPTIMIZATION
    attack_setting = WHITE_BOX
    supported_norms = [LINF]
    supported_attack_modes = [TARGETED]
    parameter_schema: dict[str, Any] = {
        "lp_threshold_step": {"type": "float", "default": 0.05, "min": 0},
        "lp_min_threshold": {"type": "float", "default": 0.1, "min": 0},
        "lp_stall_iters": {"type": "int", "default": 5, "min": 1},
        "lp_time_limit": {"type": "float", "default": 0.0, "min": 0},
        "lp_box_bound": {"type": "float", "default": 1.0, "min": 1e-12},
    }

    def validate_params(self, request: AttackRequest) -> None:
        if request.norm != LINF:
            raise ValidationError("MLA-LP 的范数标注为 L_inf（盒约束 |r|≤lp_box_bound，LP 目标为 L1 最小化）。")
        if request.attack_mode != TARGETED:
            raise ValidationError("MLA-LP 仅支持 targeted 模式（需要目标标签向量）。")
        _float_param_local(request, "lp_threshold_step", 0.05, 0.0)
        _float_param_local(request, "lp_min_threshold", 0.1, 0.0)
        _int_param_local(request, "lp_stall_iters", 5, 1)
        _float_param_local(request, "lp_time_limit", 0.0, 0.0)
        box = _float_param_local(request, "lp_box_bound", 1.0, 0.0)
        if box <= 0:
            raise ValidationError("lp_box_bound 必须大于 0。")
        lower, upper = self._get_clip_bounds()
        if lower >= upper:
            raise ValidationError("clip_bounds 必须满足下界小于上界。")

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
        device = original.device
        model = model.to(device).eval()

        target_labels = resolve_target_labels(batch=batch, request=request, device=device)
        max_iterations = max(int(request.max_iters), 1)
        threshold_step = float(request.extra_params.get("lp_threshold_step", 0.05))
        min_threshold = float(request.extra_params.get("lp_min_threshold", 0.1))
        stall_iters = int(request.extra_params.get("lp_stall_iters", 5))
        time_limit_raw = float(request.extra_params.get("lp_time_limit", 0.0))
        time_limit = time_limit_raw if time_limit_raw > 0 else None
        box = float(request.extra_params.get("lp_box_bound", 1.0))
        solver_name = "mosek" if _MOSEK_OK else "scipy-highs"

        batch_size = int(original.shape[0])
        num_labels = int(target_labels.shape[1])
        adv_examples = original.detach().clone()
        losses: list[float] = []
        success_flags: list[bool] = []
        iterations_used: list[int] = []

        for sample_index in range(batch_size):
            self._raise_if_cancelled()
            adv, used_iters, success, best_l1 = self._attack_sample(
                model=model,
                original=original[sample_index : sample_index + 1],
                target=target_labels[sample_index].detach().cpu().numpy(),
                max_iterations=max_iterations,
                threshold_step=threshold_step,
                min_threshold=min_threshold,
                stall_iters=stall_iters,
                time_limit=time_limit,
                box=box,
                sample_offset=sample_index,
                batch_size=batch_size,
                reporter=reporter,
            )
            adv_examples[sample_index] = adv
            success_flags.append(success)
            iterations_used.append(used_iters)
            losses.append(best_l1)
            self._report_iteration(
                reporter=reporter,
                step=max_iterations,
                total_steps=max_iterations,
                batch_size=batch_size,
                loss=best_l1,
            )

        return AttackArtifacts(
            adv_examples=adv_examples,
            losses=losses,
            metadata={
                "attack_category": self.category,
                "attack_setting": self.attack_setting,
                "reference": "attacks/mla_lp.py (2023ZhangML-NCEn)",
                "lp_solver": solver_name,
                "success_mask": success_flags,
                "iterations_used": iterations_used,
                "adaptation": "sigmoid-on-logits; scipy/HiGHS solver; symmetric threshold rule",
            },
        )

    def _attack_sample(
        self,
        *,
        model: torch.nn.Module,
        original: torch.Tensor,
        target: np.ndarray,
        max_iterations: int,
        threshold_step: float,
        min_threshold: float,
        stall_iters: int,
        time_limit: float | None,
        box: float,
        sample_offset: int,
        batch_size: int,
        reporter: BaseReporter,
    ) -> tuple[torch.Tensor, int, bool, float]:
        device = original.device
        clip_min, clip_max = self._get_clip_bounds()
        x = original[0].detach().cpu().numpy().astype(np.float64)
        y = (np.asarray(target) > 0.5).astype(np.float64)
        num_labels = y.shape[0]
        y_tensor = torch.as_tensor(y, device=device, dtype=torch.float32).unsqueeze(0)

        def to_tensor(arr: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(arr, device=device, dtype=original.dtype).unsqueeze(0)

        probs = _predict_probs(model, to_tensor(x))
        pred = (probs >= 0.5).astype(np.float64)
        pred_original = pred.copy()
        best_adv = x.copy()
        best_pred = pred.copy()
        adv_x = x.copy()
        thresholds = np.full(num_labels, 0.5)
        used_iterations = 0
        success = bool((best_pred == y).all())

        for iteration in range(max_iterations):
            self._raise_if_cancelled()
            if success:
                break
            used_iterations = iteration + 1
            jac, probs = _label_loss_jacobian(model, to_tensor(adv_x), y_tensor)
            probs_clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
            loss_current = -(y * np.log(probs_clipped) + (1 - y) * np.log(1 - probs_clipped))
            loss_target = -(y * np.log(thresholds) + (1 - y) * np.log(1 - thresholds))
            delta_loss = loss_target - loss_current

            if _MOSEK_OK:
                r = _solve_lp_mosek(jac, delta_loss, box)
            else:
                r = _solve_lp_scipy(jac, delta_loss, box, time_limit)
            if np.all(r == 0):
                break

            new_x = np.clip(adv_x + r.reshape(adv_x.shape), clip_min, clip_max)
            new_probs = _predict_probs(model, to_tensor(new_x))
            if iteration >= stall_iters and np.allclose(new_probs, probs, atol=1e-9):
                break

            # Adaptive thresholds: relax labels whose output stalls or stays
            # near the decision boundary (symmetric generalisation of the
            # reference hide-label rule).
            for label in range(num_labels):
                improving = (
                    new_probs[label] < probs[label]
                    if y[label] < 0.5
                    else new_probs[label] > probs[label]
                )
                near_boundary = (
                    new_probs[label] > 0.4 if y[label] < 0.5 else new_probs[label] < 0.6
                )
                if (not improving or near_boundary) and thresholds[label] > min_threshold:
                    thresholds[label] = max(thresholds[label] - threshold_step, min_threshold)

            adv_x = new_x
            probs = new_probs
            new_pred = (new_probs >= 0.5).astype(np.float64)
            eq_new = int((new_pred == y).sum())
            eq_best = int((best_pred == y).sum())
            rmsd_new = float(np.sqrt(np.mean(np.square(new_x - x))))
            rmsd_best = float(np.sqrt(np.mean(np.square(best_adv - x))))
            if eq_new > eq_best or (eq_new == eq_best and rmsd_new < rmsd_best):
                best_adv = new_x.copy()
                best_pred = new_pred.copy()
            elif eq_new < eq_best:
                adv_x = x.copy()
                best_adv = x.copy()
                best_pred = pred_original.copy()
            success = bool((best_pred == y).all())

            best_l1 = float(np.abs(best_adv - x).sum())
            self._report_iteration(
                reporter=reporter,
                step=used_iterations,
                total_steps=max_iterations,
                batch_size=batch_size,
                loss=best_l1,
                sample_offset=sample_offset,
            )

        best_l1 = float(np.abs(best_adv - x).sum())
        adv_tensor = torch.as_tensor(best_adv, device=device, dtype=original.dtype).unsqueeze(0)
        return adv_tensor, used_iterations, success, best_l1

    def _report_iteration(
        self,
        *,
        reporter: BaseReporter,
        step: int,
        total_steps: int,
        batch_size: int,
        loss: float,
        sample_offset: int = 0,
    ) -> None:
        ctx = self._require_context()
        progress = self._build_progress_payload(
            current_step=step,
            total_steps=total_steps,
            batch_size=1,
        )
        ctx.metadata["_progress"] = progress
        reporter.report_step(
            step=step,
            loss=loss,
            perturbation=loss,
            success_rate=None,
            extra={"progress": progress, "sample_index": sample_offset},
        )


def _float_param_local(request: AttackRequest, name: str, default: float, minimum: float) -> float:
    raw_value = request.extra_params.get(name, default)
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须是数值。") from exc
    if value < minimum:
        raise ValidationError(f"{name} 必须大于或等于 {minimum}。")
    return value


def _int_param_local(request: AttackRequest, name: str, default: int, minimum: int) -> int:
    raw_value = request.extra_params.get(name, default)
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} 必须是整数。") from exc
    if value < minimum:
        raise ValidationError(f"{name} 必须大于或等于 {minimum}。")
    return value
