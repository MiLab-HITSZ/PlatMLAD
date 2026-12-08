"""ML-NCEn defense training implementation for ML-GCN and ML-LIW."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision import models as torchvision_models

from adv_lib.core.exceptions import (
    DatasetConfigError,
    ModelAssetNotFoundError,
    ModelConfigError,
    ModelLoadError,
    TaskCancelledError,
    ValidationError,
)
from adv_lib.engine.reporter import BaseReporter
from adv_lib.library.defenses.base import BaseDefense
from adv_lib.library.defenses.registry import register_defense
from adv_lib.library.models.config import build_default_catalog, get_model_variant_config
from adv_lib.library.models.mlgcn_adapter import build_mlgcn_backbone, load_word_vectors
from adv_lib.library.models.mlliw_adapter import Inceptionv3Rank


def _param_bool(value: Any, default: bool = False) -> bool:
    """Parse a boolean defense parameter that may arrive as bool, number or string."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Image transforms from the reference project
# ---------------------------------------------------------------------------
class Warp:
    def __init__(self, size: int, interpolation: int = Image.BILINEAR) -> None:
        self.size = int(size)
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.resize((self.size, self.size), self.interpolation)


class MultiScaleCrop:
    def __init__(
        self,
        input_size: int | list[int],
        scales: tuple[float, ...] | None = None,
        max_distort: int = 1,
        fix_crop: bool = True,
        more_fix_crop: bool = True,
    ) -> None:
        self.scales = scales if scales is not None else [1.0, 0.875, 0.75, 0.66]
        self.max_distort = max_distort
        self.fix_crop = fix_crop
        self.more_fix_crop = more_fix_crop
        self.input_size = input_size if not isinstance(input_size, int) else [input_size, input_size]
        self.interpolation = Image.BILINEAR

    def __call__(self, img: Image.Image) -> Image.Image:
        im_size = img.size
        crop_w, crop_h, offset_w, offset_h = self._sample_crop_size(im_size)
        crop_img = img.crop((offset_w, offset_h, offset_w + crop_w, offset_h + crop_h))
        return crop_img.resize((self.input_size[0], self.input_size[1]), self.interpolation)

    def _sample_crop_size(self, im_size: tuple[int, int]) -> tuple[int, int, int, int]:
        image_w, image_h = im_size[0], im_size[1]
        base_size = min(image_w, image_h)
        crop_sizes = [int(base_size * x) for x in self.scales]
        crop_h = [self.input_size[1] if abs(x - self.input_size[1]) < 3 else x for x in crop_sizes]
        crop_w = [self.input_size[0] if abs(x - self.input_size[0]) < 3 else x for x in crop_sizes]

        pairs = []
        for i, h in enumerate(crop_h):
            for j, w in enumerate(crop_w):
                if abs(i - j) <= self.max_distort:
                    pairs.append((w, h))

        crop_pair = pairs[np.random.randint(0, len(pairs))]
        if not self.fix_crop:
            w_offset = np.random.randint(0, image_w - crop_pair[0] + 1)
            h_offset = np.random.randint(0, image_h - crop_pair[1] + 1)
        else:
            w_offset, h_offset = self._sample_fix_offset(image_w, image_h, crop_pair[0], crop_pair[1])
        return crop_pair[0], crop_pair[1], w_offset, h_offset

    def _sample_fix_offset(self, image_w: int, image_h: int, crop_w: int, crop_h: int) -> tuple[int, int]:
        offsets = self._fill_fix_offset(self.more_fix_crop, image_w, image_h, crop_w, crop_h)
        return offsets[np.random.randint(0, len(offsets))]

    @staticmethod
    def _fill_fix_offset(
        more_fix_crop: bool, image_w: int, image_h: int, crop_w: int, crop_h: int
    ) -> list[tuple[int, int]]:
        w_step = (image_w - crop_w) // 4
        h_step = (image_h - crop_h) // 4
        ret = [
            (0, 0),
            (4 * w_step, 0),
            (0, 4 * h_step),
            (4 * w_step, 4 * h_step),
            (2 * w_step, 2 * h_step),
        ]
        if more_fix_crop:
            ret.extend([
                (0, 2 * h_step),
                (4 * w_step, 2 * h_step),
                (2 * w_step, 4 * h_step),
                (2 * w_step, 0),
                (1 * w_step, 1 * h_step),
                (3 * w_step, 1 * h_step),
                (1 * w_step, 3 * h_step),
                (3 * w_step, 3 * h_step),
            ])
        return ret


# ---------------------------------------------------------------------------
# Average Precision Meter (ported from reference project)
# ---------------------------------------------------------------------------
class AveragePrecisionMeter:
    def __init__(self, difficult_examples: bool = False) -> None:
        self.difficult_examples = difficult_examples
        self.reset()

    def reset(self) -> None:
        self.scores: torch.Tensor = torch.zeros(0, 0)
        self.targets: torch.Tensor = torch.zeros(0, 0, dtype=torch.long)

    def add(self, output: torch.Tensor, target: torch.Tensor) -> None:
        if not torch.is_tensor(output):
            output = torch.from_numpy(np.asarray(output))
        if not torch.is_tensor(target):
            target = torch.from_numpy(np.asarray(target))
        if output.dim() == 1:
            output = output.view(-1, 1)
        if target.dim() == 1:
            target = target.view(-1, 1)
        if self.scores.numel() > 0:
            assert target.size(1) == self.targets.size(1)
        if self.scores.numel() == 0:
            self.scores = output.cpu().float()
            self.targets = target.cpu().long()
        else:
            self.scores = torch.cat([self.scores, output.cpu().float()], dim=0)
            self.targets = torch.cat([self.targets, target.cpu().long()], dim=0)

    def value(self) -> torch.Tensor:
        if self.scores.numel() == 0:
            return torch.zeros(1)
        ap = torch.zeros(self.scores.size(1))
        for k in range(self.scores.size(1)):
            scores = self.scores[:, k]
            targets = self.targets[:, k]
            ap[k] = self._average_precision(scores, targets)
        return ap

    def _average_precision(self, output: torch.Tensor, target: torch.Tensor) -> float:
        sorted_scores, indices = torch.sort(output, dim=0, descending=True)
        pos_count = 0.0
        total_count = 0.0
        precision_at_i = 0.0
        for i in indices:
            label = int(target[i].item())
            if self.difficult_examples and label == 0:
                continue
            if label == 1:
                pos_count += 1
            total_count += 1
            if label == 1:
                precision_at_i += pos_count / total_count
        if pos_count == 0:
            return 0.0
        return precision_at_i / pos_count

    def overall(self) -> tuple[float, float, float, float, float, float]:
        if self.scores.numel() == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        scores = self.scores.cpu().numpy()
        targets = self.targets.cpu().numpy()
        targets[targets == -1] = 0
        return self._evaluation(scores, targets)

    def _evaluation(self, scores_: np.ndarray, targets_: np.ndarray) -> tuple[float, float, float, float, float, float]:
        n, n_class = scores_.shape
        Nc = np.zeros(n_class)
        Np = np.zeros(n_class)
        Ng = np.zeros(n_class)
        for k in range(n_class):
            scores = scores_[:, k]
            targets = targets_[:, k]
            targets[targets == -1] = 0
            Ng[k] = np.sum(targets == 1)
            Np[k] = np.sum(scores >= 0)
            Nc[k] = np.sum(targets * (scores >= 0))
        Np[Np == 0] = 1
        OP = float(np.sum(Nc) / np.sum(Np))
        OR = float(np.sum(Nc) / np.sum(Ng)) if np.sum(Ng) > 0 else 0.0
        OF1 = (2 * OP * OR) / (OP + OR) if (OP + OR) > 0 else 0.0
        CP = float(np.sum(Nc / Np) / n_class)
        CR = float(np.sum(Nc / Ng) / n_class) if np.sum(Ng) > 0 else 0.0
        CF1 = (2 * CP * CR) / (CP + CR) if (CP + CR) > 0 else 0.0
        return OP, OR, OF1, CP, CR, CF1


# ---------------------------------------------------------------------------
# NCEn regularization term
# ---------------------------------------------------------------------------
def get_ncen_reg_term(
    grads_list: list[torch.Tensor],
    model_num: int,
    aggregate_device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the NCEn regularization terms (reference `get_project_loss_NC`, norm_cos).

    与参考实现 ml_liw_model/train.py 一致：
      norm: a_i = (||g_i|| - gn) / gn, b_i = sum_{j!=i} (||g_j|| - gn) / gn,
            norm_loss = log(sum_i exp(a_i * b_i)).mean()
      cos:  cos1_i = cos(g_i, g_ens), cos2_i = sum_{j!=i} cos(g_j, g_ens),
            cos_loss = log(sum_i exp(cos1_i * cos2_i)).mean()
    """

    if aggregate_device is None:
        aggregate_device = grads_list[0].device
    normalized_grads = [grad.to(aggregate_device) for grad in grads_list]

    grad_ensemble = torch.zeros_like(normalized_grads[0])
    for grad in normalized_grads:
        grad_ensemble += grad
    grad_ensemble /= model_num

    flatten_grads = [grad.reshape(grad.size(0), -1) for grad in normalized_grads]
    flatten_ensemble = grad_ensemble.reshape(grad_ensemble.size(0), -1)
    norms = [torch.norm(grad, p=2, dim=1) for grad in flatten_grads]
    g_avg = torch.zeros_like(norms[0])
    for norm in norms:
        g_avg += norm
    g_avg /= model_num

    eps = 1e-8
    batch_shape = norms[0].shape
    norm_sum = torch.zeros(batch_shape, device=aggregate_device)
    cos_sum = torch.zeros(batch_shape, device=aggregate_device)
    for i in range(model_num):
        a_i = (norms[i] - g_avg) / (g_avg + eps)
        b_i = torch.zeros(batch_shape, device=aggregate_device)
        cos1_i = F.cosine_similarity(flatten_grads[i], flatten_ensemble, dim=1)
        cos2_i = torch.zeros(batch_shape, device=aggregate_device)
        for j in range(model_num):
            if i == j:
                continue
            b_i += (norms[j] - g_avg) / (g_avg + eps)
            cos2_i += F.cosine_similarity(flatten_grads[j], flatten_ensemble, dim=1)
        norm_sum += torch.exp(a_i * b_i)
        cos_sum += torch.exp(cos1_i * cos2_i)

    reg_norm = torch.log(norm_sum).mean()
    reg_cos = torch.log(cos_sum).mean()
    return reg_cos, reg_norm


def _ranking_instance_wise_loss(probabilities: torch.Tensor, y_rank: torch.Tensor) -> torch.Tensor:
    """Zhang 参考代码的 instance_wise 排序损失（移植自 ml_liw_model/train.py）。

    scores: (N, M) 模型原始输出（logits）；y_rank: (N, M) ∈ {1 正类, -1 负类, 0 忽略}。
    对每个样本统计所有 (正类, 负类) 对的 exp(-(s_pos - s_neg)) 均值，再求和。
    """

    y_pos = torch.eq(y_rank, 1.0)
    y_neg = torch.eq(y_rank, -1.0)
    truth_matrix = torch.unsqueeze(y_pos, 2) * torch.unsqueeze(y_neg, 1)
    column = torch.unsqueeze(probabilities, 2)
    row = torch.unsqueeze(probabilities, 1)
    sub_matrix = column - row
    exp_matrix = torch.exp(-sub_matrix)
    sparse_matrix = exp_matrix * truth_matrix
    sums = torch.sum(sparse_matrix, (1, 2))
    normalizers = torch.sum(y_pos, 1) * torch.sum(y_neg, 1)
    keep = torch.logical_not(torch.eq(normalizers, torch.zeros_like(normalizers)))
    normalizers = normalizers[keep]
    sums = sums[keep]
    if normalizers.numel() == 0:
        return sums.sum()
    return torch.sum(sums / normalizers)


def ensemble_entropy(probabilities: torch.Tensor, class_num: int, model_num: int) -> torch.Tensor:
    """Compute ADP ensemble entropy from per-model class probabilities."""

    if probabilities.size(1) != class_num * model_num:
        raise ValidationError("ADP ensemble entropy expects model_num * class_num probability columns.")

    probability_chunks = torch.split(probabilities, class_num, dim=-1)
    ensemble_probability = torch.zeros_like(probability_chunks[0])
    for probability in probability_chunks:
        ensemble_probability = ensemble_probability + probability / model_num
    ensemble_probability = torch.clamp(ensemble_probability, min=1e-8, max=1.0)
    return torch.sum(-ensemble_probability * torch.log(ensemble_probability), dim=-1)


def adp_log_det(
    target: torch.Tensor,
    probabilities: torch.Tensor,
    *,
    model_num: int,
    class_num: int,
    mask: torch.Tensor | None = None,
    det_offset: float = 1e-6,
) -> torch.Tensor:
    """Compute ADP log-det diversity over non-positive labels without hard-coded CUDA."""

    if probabilities.size(1) != class_num * model_num:
        raise ValidationError("ADP log_det expects model_num * class_num probability columns.")
    if target.size(1) != class_num:
        raise ValidationError("ADP log_det expects one target column per class.")

    target_on_device = target.to(device=probabilities.device, dtype=probabilities.dtype)
    mask_on_device = None if mask is None else mask.to(device=probabilities.device, dtype=probabilities.dtype)
    probability_chunks = torch.split(probabilities, class_num, dim=1)
    probability_stack = torch.stack(probability_chunks, dim=1)
    identity = torch.eye(model_num, device=probabilities.device, dtype=probabilities.dtype)

    values: list[torch.Tensor] = []
    for sample_index in range(probability_stack.size(0)):
        negative_mask = target_on_device[sample_index] <= 0.5
        if mask_on_device is not None:
            negative_mask = negative_mask & (mask_on_device[sample_index] > 0)
        if not torch.any(negative_mask):
            values.append(torch.zeros((), device=probabilities.device, dtype=probabilities.dtype))
            continue

        selected_probabilities = probability_stack[sample_index, :, negative_mask]
        selected_probabilities = F.normalize(selected_probabilities, p=2, dim=1, eps=1e-8)
        matrix = selected_probabilities @ selected_probabilities.transpose(0, 1)
        sign, log_abs_det = torch.linalg.slogdet(matrix + det_offset * identity)
        values.append(torch.where(sign > 0, log_abs_det, torch.zeros_like(log_abs_det)))

    if not values:
        return torch.zeros(0, device=probabilities.device, dtype=probabilities.dtype)
    return torch.stack(values)


# ---------------------------------------------------------------------------
# Dataset wrapper that injects word-vectors for ML-GCN
# ---------------------------------------------------------------------------
class MLGCNTrainingDataset(Dataset[Any]):
    def __init__(self, base_dataset: Dataset[Any], word_vec: np.ndarray) -> None:
        self.base = base_dataset
        self.word_vec = torch.from_numpy(np.float32(word_vec))

    def __len__(self) -> int:
        return len(self.base)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> tuple[Any, torch.Tensor]:
        img, target, name = self.base[idx]
        return (img, name, self.word_vec), target


# ---------------------------------------------------------------------------
# Defense implementation
# ---------------------------------------------------------------------------
@register_defense("ml_ncen")
class MLNCEnDefense(BaseDefense):
    name = "ml_ncen"
    display_name = "ML-NCEn"
    supported_model_names = {"mlgcn", "mlliw"}
    default_freeze_backbone = False
    parameter_schema = {
        "epochs": {"type": "int", "default": 100, "min": 1},
        "batch_size": {"type": "int", "default": 16, "min": 1},
        "lr": {"type": "float", "default": 0.01, "min": 0},
        "lrp": {"type": "float", "default": 0.1, "min": 0},
        "momentum": {"type": "float", "default": 0.9, "min": 0},
        "weight_decay": {"type": "float", "default": 1e-4, "min": 0},
        "model_num": {"type": "int", "default": 3, "min": 2},
        "para_norm": {"type": "float", "default": 0.06, "min": 0},
        "para_cos": {"type": "float", "default": 0.06, "min": 0},
        "epoch_step": {"type": "list_int", "default": [40]},
        "save_path": {"type": "str", "required": True},
        "image_size": {"type": "int", "default": 448, "min": 1},
        "workers": {"type": "int", "default": 0, "min": 0},
    }

    def run(
        self,
        *,
        request: Any,
        model_provider: Any,
        dataset_provider: Any,
        reporter: BaseReporter,
        cancel_event: Any,
    ) -> dict[str, Any]:
        devices = self.resolve_devices(request.device)
        device = devices[0]
        model_name = request.model_name.lower()
        dataset_name = request.dataset_name.lower()
        epochs = int(request.extra_params.get("epochs", 100))
        batch_size = int(request.extra_params.get("batch_size", 16))
        test_batch_size = int(request.extra_params.get("test_batch_size", 32))
        lr = float(request.extra_params.get("lr", 0.01))
        lrp = float(request.extra_params.get("lrp", 0.1))
        momentum = float(request.extra_params.get("momentum", 0.9))
        weight_decay = float(request.extra_params.get("weight_decay", 1e-4))
        model_num = int(request.extra_params.get("model_num", 3))
        para_norm = float(request.extra_params.get("para_norm", 0.06))
        para_cos = float(request.extra_params.get("para_cos", 0.06))
        div_weight = float(request.extra_params.get("div_weight", 0.1))
        eq_weight = float(request.extra_params.get("eq_weight", 10.0))
        proj_weight = float(request.extra_params.get("proj_weight", 0.5))
        entropy_weight = float(request.extra_params.get("entropy_weight", 2.0))
        det_weight = float(request.extra_params.get("det_weight", 0.5))
        freeze_backbone = _param_bool(
            request.extra_params.get("freeze_backbone"), self.default_freeze_backbone
        )
        self._base_loss = str(request.extra_params.get("base_loss") or "bce")
        epoch_step_raw = request.extra_params.get("epoch_step", [40])
        epoch_step = [int(x) for x in epoch_step_raw] if isinstance(epoch_step_raw, (list, tuple)) else [40]
        save_path = self.resolve_save_path(request.extra_params.get("save_path", ""))
        image_size = int(request.extra_params.get("image_size", 448))
        workers = int(request.extra_params.get("workers", 0))
        seed = request.seed

        if model_name not in self.supported_model_names:
            raise ModelConfigError(f"{self.name} 暂不支持模型 '{model_name}'。")

        save_path.mkdir(parents=True, exist_ok=True)

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        reporter.log(
            f"开始 {self.display_name} 防御训练：模型={model_name}，数据集={dataset_name}，设备={','.join(str(item) for item in devices)}。"
        )

        # Resolve catalog config
        catalog = build_default_catalog()
        model_config = get_model_variant_config(model_name=model_name, dataset_name=dataset_name, catalog=catalog)
        initial_checkpoint_path = self.resolve_initial_checkpoint_path(model_config, request.checkpoint_path)

        # Build dataloaders
        train_loader, val_loader = self._build_dataloaders(
            dataset_name=dataset_name,
            model_name=model_name,
            model_config=model_config,
            batch_size=batch_size,
            test_batch_size=test_batch_size,
            image_size=image_size,
            workers=workers,
            seed=seed,
        )

        # Build models
        model_list, optimizer_list, scheduler_list, model_devices = self._build_models(
            model_name=model_name,
            model_config=model_config,
            devices=devices,
            model_num=model_num,
            lr=lr,
            lrp=lrp,
            momentum=momentum,
            weight_decay=weight_decay,
            epoch_step=epoch_step,
            checkpoint_path=initial_checkpoint_path,
            freeze_backbone=freeze_backbone,
        )

        best_mAP = 0.0
        best_epoch = 0
        saved_files: list[str] = []

        # ---- 防御有效性评测：训练前基线 ASR ----
        eval_attack_name = str(request.extra_params.get("eval_attack_name") or "").strip()
        baseline_eval: dict[str, Any] | None = None
        if eval_attack_name:
            reporter.log(f"防御有效性评测：训练前以 '{eval_attack_name}' 攻击原始模型……")
            baseline_eval = self._run_attack_eval(
                request=request,
                model=None,
                device=device,
                model_provider=model_provider,
                reporter=reporter,
                cancel_event=cancel_event,
                stage="baseline",
            )
            reporter.log(
                f"训练前基线：ASR={baseline_eval.get('success_rate')}"
                f"（mAP={baseline_eval.get('map')}）"
            )
            if isinstance(baseline_eval.get("success_rate"), (int, float)):
                reporter.log_metric("baseline_asr", float(baseline_eval["success_rate"]), step=0)

        for epoch in range(1, epochs + 1):
            self._raise_if_cancelled(
                cancel_event,
                progress=self._build_progress(epoch - 1, epochs, best_mAP),
            )

            reporter.log(f"Epoch {epoch}/{epochs} 开始训练，lr={optimizer_list[0].param_groups[0]['lr']:.6f}")
            train_loss = self._train_epoch(
                model_list=model_list,
                optimizer_list=optimizer_list,
                train_loader=train_loader,
                device=device,
                model_devices=model_devices,
                model_num=model_num,
                para_norm=para_norm,
                para_cos=para_cos,
                div_weight=div_weight,
                eq_weight=eq_weight,
                proj_weight=proj_weight,
                entropy_weight=entropy_weight,
                det_weight=det_weight,
                reporter=reporter,
                cancel_event=cancel_event,
                epoch=epoch,
                total_epochs=epochs,
            )
            reporter.log_metric("train_loss", train_loss, step=epoch)
            self._raise_if_cancelled(cancel_event, progress=self._build_progress(epoch - 1, epochs, best_mAP))

            val_loss, mAP = self._evaluate(
                model_list=model_list,
                val_loader=val_loader,
                device=device,
                model_devices=model_devices,
                model_num=model_num,
                reporter=reporter,
                cancel_event=cancel_event,
                epoch=epoch,
                total_epochs=epochs,
            )
            reporter.log_metric("val_loss", val_loss, step=epoch)
            reporter.log_metric("val_mAP", mAP, step=epoch)

            for scheduler in scheduler_list:
                scheduler.step()

            is_best = mAP > best_mAP
            if is_best:
                best_mAP = mAP
                best_epoch = epoch
                reporter.log(f" *** 新的最佳 mAP: {best_mAP:.3f} (epoch {epoch})")

            for i, model in enumerate(model_list):
                filename = f"{i}_checkpoint.pth.tar"
                filepath = save_path / filename
                torch.save(model.state_dict(), filepath)
                if is_best:
                    best_filename = f"{i}_model_best.pth.tar"
                    best_filepath = save_path / best_filename
                    shutil.copyfile(filepath, best_filepath)
                    if str(best_filepath) not in saved_files:
                        saved_files.append(str(best_filepath))
                if str(filepath) not in saved_files:
                    saved_files.append(str(filepath))

            progress = self._build_progress(epoch, epochs, mAP)
            reporter.report_step(
                step=epoch,
                loss=None,
                perturbation=None,
                success_rate=None,
                extra={"progress": progress, "val_mAP": mAP, "best_mAP": best_mAP},
            )

        reporter.log(f"训练完成。最佳 mAP: {best_mAP:.3f} (epoch {best_epoch})")

        # ---- 防御有效性评测：训练后集成模型 ASR ----
        defended_eval: dict[str, Any] | None = None
        if eval_attack_name:
            reporter.log(f"防御有效性评测：训练后以 '{eval_attack_name}' 攻击 {model_num} 成员集成模型……")
            del model_list, optimizer_list, scheduler_list
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            defended_eval = self._run_attack_eval(
                request=request,
                model=None,
                device=device,
                model_provider=model_provider,
                reporter=reporter,
                cancel_event=cancel_event,
                stage="defended",
                val_loader=val_loader,
            )
            reporter.log(
                f"防御后集成：ASR={defended_eval.get('success_rate')}"
                f"（集成 mAP={defended_eval.get('map')}）"
            )
            if isinstance(defended_eval.get("success_rate"), (int, float)):
                reporter.log_metric("defended_ensemble_asr", float(defended_eval["success_rate"]), step=epochs)
            if isinstance(defended_eval.get("map"), (int, float)):
                reporter.log_metric("defended_ensemble_map", float(defended_eval["map"]), step=epochs)

        result: dict[str, Any] = {
            "best_mAP": best_mAP,
            "best_epoch": best_epoch,
            "saved_files": saved_files,
            "defense_name": self.name,
            "model_name": model_name,
            "dataset_name": dataset_name,
        }
        if baseline_eval is not None:
            result["eval_attack_name"] = eval_attack_name
            result["baseline_eval"] = baseline_eval
            result["defended_eval"] = defended_eval
            reporter.set_metric("baseline_asr", baseline_eval.get("success_rate"))
            if defended_eval is not None:
                reporter.set_metric("defended_ensemble_asr", defended_eval.get("success_rate"))
                reporter.set_metric("defended_ensemble_map", defended_eval.get("map"))
        return result

    # -----------------------------------------------------------------------
    # 防御有效性评测辅助
    # -----------------------------------------------------------------------
    def _run_attack_eval(
        self,
        *,
        request: Any,
        model: nn.Module | None,
        device: torch.device,
        model_provider: Any,
        reporter: BaseReporter,
        cancel_event: Any,
        stage: str,
        val_loader: DataLoader[Any] | None = None,
    ) -> dict[str, Any]:
        """用平台攻击引擎评测给定模型（单模型或集成）在选定攻击下的 ASR。

        stage="baseline" 时 model 传 None，自动用初始 checkpoint 加载单个模型；
        stage="defended" 时从 save_path 加载全部成员的 best checkpoint 组成集成。
        """

        from adv_lib.core.types import ModelBundle
        from adv_lib.engine.attack_engine_v2 import AttackEngine
        from adv_lib.engine.reporter import MemoryReporter
        from adv_lib.library.attacks.registry import get_attack_class
        from adv_lib.library.datasets.catalog_provider import CatalogDatasetProvider
        from adv_lib.schemas.attack_request import AttackRequest

        extra = request.extra_params
        attack_name = str(extra.get("eval_attack_name"))
        attack_cls = get_attack_class(attack_name)
        supported_norms = list(getattr(attack_cls, "supported_norms", ["L_inf"]))
        norm = supported_norms[0]
        category = getattr(attack_cls, "category", "gradient")
        default_iters = 100 if category == "optimization" else 20
        epsilon = extra.get("eval_epsilon")
        if epsilon in (None, ""):
            epsilon = {"L_inf": 0.03, "L2": 10.0, "L0": 1.0}.get(norm, 0.03)
        max_iters = extra.get("eval_max_iters")
        max_iters = int(max_iters) if max_iters not in (None, "") else default_iters
        max_queries = extra.get("eval_max_queries")
        max_queries = int(max_queries) if max_queries not in (None, "") else 1000
        sample_count = int(extra.get("eval_sample_count", 100))
        target_strategy = str(extra.get("eval_target_strategy") or "hide_all")
        step_size = 0.01 if norm == "L_inf" else max(float(epsilon) / 10.0, 1e-3)
        attack_modes = list(getattr(attack_cls, "supported_attack_modes", ["untargeted", "targeted"]))
        attack_mode = "targeted" if "targeted" in attack_modes else attack_modes[0]

        def load_bundle(checkpoint_path: str | None) -> ModelBundle:
            return model_provider.get_model_bundle(
                request=AttackRequest(
                    attack_name=attack_name,
                    model_name=request.model_name,
                    dataset_name=request.dataset_name,
                    device=str(device),
                    checkpoint_path=checkpoint_path,
                )
            )

        if stage == "defended":
            model_num = int(extra.get("model_num", 3))
            save_path = Path(str(extra.get("save_path")))
            members: list[nn.Module] = []
            metadata: dict[str, Any] = {}
            for index in range(model_num):
                bundle = load_bundle(str(save_path / f"{index}_model_best.pth.tar"))
                members.append(bundle.model)
                metadata = dict(bundle.metadata)
            eval_model: nn.Module = _EnsembleModel(members).to(device).eval()
            metadata["resolved_checkpoint_path"] = str(save_path / "*_model_best (ensemble)")
        else:
            bundle = load_bundle(request.checkpoint_path)
            eval_model = bundle.model
            metadata = dict(bundle.metadata)

        class _StaticProvider:
            def get_model_bundle(self, *, request):  # noqa: ANN001
                return ModelBundle(model=eval_model, metadata=dict(metadata))

        attack_request = AttackRequest(
            attack_name=attack_name,
            model_name=request.model_name,
            dataset_name=request.dataset_name,
            attack_mode=attack_mode,
            norm=norm,
            epsilon=float(epsilon),
            step_size=step_size,
            max_iters=max_iters,
            device=str(device),
            seed=request.seed,
            extra_params={
                "batch_size": 10,
                "sample_count": sample_count,
                "target_strategy": target_strategy if attack_mode == "targeted" else None,
                "require_clean_correct": True,
                "max_queries": max_queries,
                "early_stop_threshold": 10.0,
                "binary_search_steps": 5,
                "cancel_event": cancel_event,
            },
        )
        engine = AttackEngine(
            model_provider=_StaticProvider(),
            dataset_provider=CatalogDatasetProvider(),
            reporter=MemoryReporter(),
        )
        result = engine.run(attack_request)
        metrics = result.metrics

        evaluated_map = None
        if val_loader is not None:
            meter = AveragePrecisionMeter()
            with torch.no_grad():
                for batch_index, batch in enumerate(val_loader):
                    inputs, target = self.extract_inputs_and_target(batch)
                    feature, _ = self.move_inputs_to_device(inputs, device)
                    output = eval_model(feature)
                    meter.add(torch.sigmoid(output).cpu(), target)
                    if batch_index >= 7:
                        break
            evaluated_map = round(float(meter.value().mean()) * 100, 2)

        return {
            "stage": stage,
            "attack_name": attack_name,
            "attack_mode": attack_mode,
            "norm": norm,
            "epsilon": float(epsilon),
            "max_iters": max_iters,
            "max_queries": max_queries,
            "sample_count": sample_count,
            "target_strategy": target_strategy if attack_mode == "targeted" else None,
            "success_rate": metrics.get("success_rate"),
            "linf_mean": metrics.get("linf_mean"),
            "l2_mean": metrics.get("l2_mean"),
            "queries_mean": metrics.get("queries_mean"),
            "map": evaluated_map,
        }



    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------
    @staticmethod
    def resolve_save_path(raw_save_path: Any) -> Path:
        save_path_text = str(raw_save_path or "").strip()
        if not save_path_text:
            raise ValidationError("防御训练必须提供 save_path。")
        return Path(save_path_text).expanduser().resolve()

    @staticmethod
    def resolve_initial_checkpoint_path(model_config: Any, checkpoint_path: str | None) -> Path | None:
        del model_config
        if not checkpoint_path:
            return None
        return Path(checkpoint_path).expanduser().resolve()

    @staticmethod
    def prepare_multilabel_targets(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return BCE targets and masks for clean {0,1} or raw VOC {-1,0,1} labels."""

        target_float = target.to(dtype=torch.float32)
        if (target_float == -1).any():
            mask_positive = (target_float == 1).to(dtype=torch.float32)
            mask_negative = (target_float == -1).to(dtype=torch.float32)
            bce_mask = mask_positive + mask_negative
            target_bce = mask_positive.clone()
            return target_bce, mask_positive, mask_negative, bce_mask

        target_bce = target_float
        mask_positive = (target_bce == 1).to(dtype=torch.float32)
        mask_negative = (target_bce == 0).to(dtype=torch.float32)
        bce_mask = torch.ones_like(target_bce)
        return target_bce, mask_positive, mask_negative, bce_mask

    @staticmethod
    def extract_inputs_and_target(batch: Any) -> tuple[Any, torch.Tensor]:
        if isinstance(batch, dict):
            return batch["inputs"], batch["labels"]
        if isinstance(batch, (list, tuple)):
            if len(batch) == 2:
                return batch[0], batch[1]
            if len(batch) == 3:
                return batch[0], batch[1]
        raise ValidationError("无法解析防御训练 batch，期望 dict、二元组或三元组。")

    @staticmethod
    def move_inputs_to_device(inputs: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(inputs, (list, tuple)) and len(inputs) == 3:
            return inputs[0].to(device), inputs[2].to(device)
        return inputs.to(device), None

    @staticmethod
    def get_batch_size(inputs: Any) -> int:
        if isinstance(inputs, (list, tuple)) and len(inputs) == 3:
            return int(inputs[0].size(0))
        return int(inputs.size(0))

    @staticmethod
    def mean_losses_on_device(losses: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        total = torch.zeros((), device=device)
        for loss in losses:
            total = total + loss.to(device)
        return total / max(len(losses), 1)

    @staticmethod
    def _raise_if_cancelled(cancel_event: Any, *, progress: dict[str, Any] | None = None) -> None:
        if cancel_event is None or not getattr(cancel_event, "is_set", lambda: False)():
            return
        details: dict[str, Any] = {}
        if isinstance(progress, dict):
            details["progress"] = progress
        raise TaskCancelledError("任务已取消。", details=details)

    @staticmethod
    def _load_checkpoint_state_dict(
        checkpoint_path: Path,
        *,
        strip_wrapped_model_prefix: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not checkpoint_path.exists():
            raise ModelAssetNotFoundError(
                f"防御训练缺少初始 checkpoint：'{checkpoint_path}'。",
                details={"path": str(checkpoint_path)},
            )
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
        except OSError as error:
            raise ModelLoadError(f"加载防御训练 checkpoint 失败：'{checkpoint_path}'。") from error
        except RuntimeError as error:
            raise ModelLoadError(f"反序列化防御训练 checkpoint 失败：'{checkpoint_path}'。") from error

        if isinstance(checkpoint, Mapping):
            for key in ("state_dict", "model_state_dict", "model"):
                maybe_state_dict = checkpoint.get(key)
                if isinstance(maybe_state_dict, Mapping):
                    checkpoint = maybe_state_dict
                    break
        if not isinstance(checkpoint, Mapping):
            raise ModelLoadError(f"防御训练 checkpoint '{checkpoint_path}' 中未找到 state dict。")

        state_dict: dict[str, torch.Tensor] = {}
        for key, value in checkpoint.items():
            if not isinstance(value, torch.Tensor):
                continue
            normalized_key = str(key)
            if normalized_key.startswith("module."):
                normalized_key = normalized_key[7:]
            if strip_wrapped_model_prefix and normalized_key.startswith("model."):
                normalized_key = normalized_key[6:]
            if strip_wrapped_model_prefix and normalized_key == "inp":
                continue
            state_dict[normalized_key] = value
        if not state_dict:
            raise ModelLoadError(f"防御训练 checkpoint '{checkpoint_path}' 中未找到张量参数。")
        return state_dict

    @staticmethod
    def _load_compatible_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor], checkpoint_path: Path) -> None:
        model_keys = set(model.state_dict().keys())
        matching_keys = model_keys.intersection(state_dict.keys())
        if not matching_keys:
            raise ModelLoadError(f"防御训练 checkpoint '{checkpoint_path}' 与模型结构不匹配。")
        try:
            model.load_state_dict(state_dict, strict=False)
        except RuntimeError as error:
            raise ModelLoadError(f"防御训练 checkpoint '{checkpoint_path}' 与模型结构不匹配。") from error

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        return MLNCEnDefense.resolve_devices(device_name)[0]

    @staticmethod
    def resolve_devices(device_name: str) -> list[torch.device]:
        raw_devices = [part.strip() for part in str(device_name or "cpu").split(",") if part.strip()]
        if not raw_devices:
            raw_devices = ["cpu"]
        if any(item.lower().startswith("cuda") for item in raw_devices) and not torch.cuda.is_available():
            return [torch.device("cpu")]
        return [torch.device(item) for item in raw_devices]

    @staticmethod
    def assign_model_devices(devices: list[torch.device], model_num: int) -> list[torch.device]:
        if not devices:
            devices = [torch.device("cpu")]
        return [devices[index % len(devices)] for index in range(model_num)]

    @staticmethod
    def configure_worker_sharing_strategy(*, workers: int) -> None:
        if workers <= 0:
            return
        try:
            available_strategies = torch.multiprocessing.get_all_sharing_strategies()
            current_strategy = torch.multiprocessing.get_sharing_strategy()
        except (AttributeError, RuntimeError):
            return
        if current_strategy == "file_system" or "file_system" not in available_strategies:
            return
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except RuntimeError:
            return

    def _build_dataloaders(
        self,
        *,
        dataset_name: str,
        model_name: str,
        model_config: Any,
        batch_size: int,
        test_batch_size: int,
        image_size: int,
        workers: int,
        seed: int | None,
    ) -> tuple[DataLoader[Any], DataLoader[Any]]:
        from adv_lib.library.datasets.catalog_provider import build_default_dataset_catalog, get_dataset_variant_config
        from adv_lib.library.datasets.voc_adapter import VocClassificationDataset

        ds_catalog = build_default_dataset_catalog()
        ds_config = get_dataset_variant_config(dataset_name=dataset_name, catalog=ds_catalog)
        root = ds_config.root

        if model_name == "mlgcn":
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        else:
            # ML-LIW: Inceptionv3Rank performs its own (0.5,0.5) normalization.
            # Do not apply ImageNet normalization here.
            normalize = transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])

        train_transform = transforms.Compose([
            MultiScaleCrop(image_size, scales=(1.0, 0.875, 0.75, 0.66, 0.5), max_distort=2),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        val_transform = transforms.Compose([
            Warp(image_size),
            transforms.ToTensor(),
            normalize,
        ])

        if dataset_name in {"voc2007", "voc2012"}:
            if dataset_name == "voc2007":
                train_split = "train"
            else:
                train_split = "train"

            # 关键修复: 与攻击一致, 必须从 catalog 配置解析 image_dir / csv_path 再传入。
            # 否则 VocClassificationDataset 会回退到错误的默认目录 root/files/JPEGImages,
            # 导致防御训练找不到图像 (攻击走 CatalogDatasetProvider._build_dataset 会正确传入)。
            image_dir = (
                ds_config.resolve_path_template(ds_config.images_dir_template, split=train_split)
                if ds_config.images_dir_template
                else None
            )
            train_csv_path = (
                ds_config.resolve_path_template(ds_config.annotation_csv_template, split=train_split)
                if ds_config.annotation_csv_template
                else None
            )

            train_dataset = VocClassificationDataset(
                root=root,
                dataset_name=dataset_name,
                split=train_split,
                transform=train_transform,
                image_dir=image_dir,
                csv_path=train_csv_path,
            )
        else:
            raise DatasetConfigError(f"ML-NCEn 暂不支持数据集 '{dataset_name}'。")

        if model_name == "mlgcn":
            if model_config.word_vec_path is None:
                raise ModelConfigError("ML-GCN 防御训练需要 word_vec_path。")
            word_vec = load_word_vectors(model_config.word_vec_path, num_classes=model_config.num_classes)
            train_dataset = MLGCNTrainingDataset(train_dataset, word_vec)

        # 与原始训练代码一致（ml_gcn_model/train.py）：训练集随机划分 80% 训练 / 20% 验证，
        # 官方 test 集不参与防御训练，仅用于攻击评测。
        split_generator = torch.Generator().manual_seed(seed if seed is not None else 0)
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size], generator=split_generator
        )

        generator: torch.Generator | None = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)

        self.configure_worker_sharing_strategy(workers=workers)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
            generator=generator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=test_batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        )
        return train_loader, val_loader

    def _build_models(
        self,
        *,
        model_name: str,
        model_config: Any,
        devices: list[torch.device],
        model_num: int,
        lr: float,
        lrp: float,
        momentum: float,
        weight_decay: float,
        epoch_step: list[int],
        checkpoint_path: Path | None,
        freeze_backbone: bool = False,
    ) -> tuple[list[nn.Module], list[optim.Optimizer], list[Any], list[torch.device]]:
        model_list: list[nn.Module] = []
        optimizer_list: list[optim.Optimizer] = []
        scheduler_list: list[Any] = []
        model_devices = self.assign_model_devices(devices, model_num)

        if model_name == "mlgcn":
            if model_config.adj_path is None or model_config.word_vec_path is None:
                raise ModelConfigError("ML-GCN 防御训练需要 adj_path 和 word_vec_path。")
            state_dict = (
                None
                if checkpoint_path is None
                else self._load_checkpoint_state_dict(checkpoint_path, strip_wrapped_model_prefix=True)
            )
            for model_device in model_devices:
                # 从零训练（无初始 checkpoint）时，与原始代码一致使用 ImageNet
                # 预训练骨干 + 随机初始化 GCN 头；成员按序构建，头部初始化各异。
                model = build_mlgcn_backbone(
                    num_classes=model_config.num_classes,
                    adj_path=model_config.adj_path,
                    t=model_config.graph_threshold,
                    pretrained_imagenet=checkpoint_path is None,
                )
                if state_dict is not None and checkpoint_path is not None:
                    self._load_compatible_state_dict(model, state_dict, checkpoint_path)
                model = model.to(model_device)
                model_list.append(model)
                if freeze_backbone:
                    # 与参考代码 train_adp 一致：冻结 ImageNet 骨干，仅训练 GCN 头，
                    # 避免 ADP 熵项在全网络微调下摧毁阈值校准。
                    for param in model.features.parameters():
                        param.requires_grad_(False)
                    head_params = list(model.gc1.parameters()) + list(model.gc2.parameters())
                    optimizer = optim.Adam(head_params, lr=lr, weight_decay=weight_decay)
                    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.9)
                else:
                    optimizer = optim.SGD(
                        model.get_config_optim(lr, lrp),
                        lr=lr,
                        momentum=momentum,
                        weight_decay=weight_decay,
                    )
                    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=epoch_step, gamma=0.1)
                optimizer_list.append(optimizer)
                scheduler_list.append(scheduler)
        elif model_name == "mlliw":
            state_dict = None if checkpoint_path is None else self._load_checkpoint_state_dict(checkpoint_path)
            for model_device in model_devices:
                try:
                    base = torchvision_models.inception_v3(weights=None, init_weights=False)
                except TypeError:
                    base = torchvision_models.inception_v3(pretrained=False)
                base.aux_logits = False
                for param in base.parameters():
                    param.requires_grad = False
                model = Inceptionv3Rank(base, num_classes=model_config.num_classes)
                if state_dict is not None and checkpoint_path is not None:
                    self._load_compatible_state_dict(model, state_dict, checkpoint_path)
                model = model.to(model_device)
                model_list.append(model)
                optimizer = optim.Adam(model.model.fc.parameters(), lr=lr, weight_decay=weight_decay)
                optimizer_list.append(optimizer)
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.9)
                scheduler_list.append(scheduler)
        else:
            raise ModelConfigError(f"ML-NCEn 暂不支持模型 '{model_name}'。")

        return model_list, optimizer_list, scheduler_list, model_devices

    def _train_epoch(
        self,
        *,
        model_list: list[nn.Module],
        optimizer_list: list[optim.Optimizer],
        train_loader: DataLoader[Any],
        device: torch.device,
        model_devices: list[torch.device] | None = None,
        model_num: int,
        para_norm: float,
        para_cos: float,
        div_weight: float = 0.1,
        eq_weight: float = 10.0,
        proj_weight: float = 0.5,
        entropy_weight: float = 2.0,
        det_weight: float = 0.5,
        reporter: BaseReporter,
        cancel_event: Any,
        epoch: int,
        total_epochs: int,
    ) -> float:
        for model in model_list:
            model.train()

        if model_devices is None:
            model_devices = [device for _ in model_list]
        aggregate_device = model_devices[0] if model_devices else device

        total_loss = 0.0
        total_size = 0
        total_batches = self.get_loader_length(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            self._raise_if_cancelled(
                cancel_event,
                progress=self._build_batch_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    batch_size=1,
                ),
            )

            inputs, target = self.extract_inputs_and_target(batch)
            target_bce, mask_P, mask_N, bce_mask = self.prepare_multilabel_targets(target)
            batch_size = self.get_batch_size(inputs)

            for optimizer in optimizer_list:
                optimizer.zero_grad()

            feature_list: list[torch.Tensor] = []
            loss_bce_list: list[torch.Tensor] = []

            for i, model in enumerate(model_list):
                model_device = model_devices[i]
                feature, inp = self.move_inputs_to_device(inputs, model_device)
                f = feature.clone().detach()
                f.requires_grad = True
                feature_list.append(f)

                target_i = target_bce.to(model_device)
                bce_mask_i = bce_mask.to(model_device)

                if inp is not None:
                    output = model(f, inp)
                else:
                    output = model(f)

                pixel_bce = F.binary_cross_entropy_with_logits(output, target_i, reduction="none")
                loss_bce_list.append((pixel_bce * bce_mask_i).sum() / (bce_mask_i.sum() + 1e-8))

            # 与参考 train_ncen 一致：对集成总损失求输入梯度，计算单个 NCEn 正则项
            avg_loss = self.mean_losses_on_device(loss_bce_list, aggregate_device)
            x_grads = torch.autograd.grad(
                avg_loss,
                feature_list,
                create_graph=True,
                allow_unused=False,
            )
            reg_cos, reg_norm = get_ncen_reg_term(
                list(x_grads), len(model_list), aggregate_device=aggregate_device
            )
            reg_loss = para_cos * reg_cos + para_norm * reg_norm
            total_train_loss = avg_loss.to(aggregate_device) + reg_loss
            total_train_loss.backward()

            for model in model_list:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

            for optimizer in optimizer_list:
                optimizer.step()

            total_loss += total_train_loss.item()
            total_size += batch_size
            self._report_training_batch_progress(
                reporter=reporter,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_idx + 1,
                total_batches=total_batches,
                batch_size=batch_size,
                loss=total_train_loss.item(),
            )

        return total_loss / max(total_size, 1)

    def _evaluate(
        self,
        *,
        model_list: list[nn.Module],
        val_loader: DataLoader[Any],
        device: torch.device,
        model_devices: list[torch.device] | None = None,
        model_num: int,
        reporter: BaseReporter,
        cancel_event: Any,
        epoch: int,
        total_epochs: int,
    ) -> tuple[float, float]:
        for model in model_list:
            model.eval()

        if model_devices is None:
            model_devices = [device for _ in model_list]
        aggregate_device = model_devices[0] if model_devices else device

        test_loss = 0.0
        ap_meter = AveragePrecisionMeter(difficult_examples=False)
        ap_meter.reset()

        with torch.no_grad():
            for batch in val_loader:
                self._raise_if_cancelled(cancel_event, progress=self._build_progress(epoch - 1, total_epochs, 0.0))

                inputs, target = self.extract_inputs_and_target(batch)
                target_bce, _, _, bce_mask = self.prepare_multilabel_targets(target)

                output_sum = None
                loss = 0.0
                for i, model in enumerate(model_list):
                    model_device = model_devices[i]
                    feature, inp = self.move_inputs_to_device(inputs, model_device)
                    target_i = target_bce.to(model_device)
                    bce_mask_i = bce_mask.to(model_device)
                    if inp is not None:
                        o = model(feature, inp)
                    else:
                        o = model(feature)
                    pixel_bce = F.binary_cross_entropy_with_logits(o, target_i, reduction="none")
                    masked_loss = (pixel_bce * bce_mask_i).sum() / (bce_mask_i.sum() + 1e-8)
                    loss += masked_loss.item() / model_num
                    if output_sum is None:
                        output_sum = o.to(aggregate_device)
                    else:
                        output_sum += o.to(aggregate_device)

                output = output_sum / model_num
                test_loss += loss
                ap_meter.add(output.cpu().data, target.cpu().data)

        mAP = 100.0 * ap_meter.value().mean().item()
        OP, OR, OF1, CP, CR, CF1 = ap_meter.overall()
        reporter.log(f"Val: Loss {test_loss / len(val_loader):.4f}, mAP {mAP:.3f}, OP {OP:.4f}, OR {OR:.4f}, OF1 {OF1:.4f}")
        return test_loss / max(len(val_loader), 1), mAP

    @staticmethod
    def _build_progress(epoch: int, total_epochs: int, mAP: float) -> dict[str, Any]:
        safe_total = max(int(total_epochs), 1)
        safe_epoch = min(max(int(epoch), 0), safe_total)
        return {
            "current_batch": safe_epoch,
            "total_batches": safe_total,
            "current_step": safe_epoch,
            "total_steps": safe_total,
            "batch_size": 1,
            "parallel_image_count": 1,
            "completed_images": safe_epoch,
            "target_image_count": safe_total,
            "progress_percent": round((safe_epoch / safe_total) * 100.0, 2),
            "mode": "epochs",
            "val_mAP": round(mAP, 3),
        }

    @staticmethod
    def get_loader_length(loader: Any) -> int:
        try:
            return max(int(len(loader)), 1)
        except (TypeError, AttributeError):
            return 1

    @staticmethod
    def _build_batch_progress(
        *,
        epoch: int,
        total_epochs: int,
        batch_index: int,
        total_batches: int,
        batch_size: int,
        mAP: float = 0.0,
    ) -> dict[str, Any]:
        safe_total_epochs = max(int(total_epochs), 1)
        safe_epoch = min(max(int(epoch), 1), safe_total_epochs)
        safe_total_batches = max(int(total_batches), 1)
        safe_batch_index = min(max(int(batch_index), 0), safe_total_batches)
        safe_batch_size = max(int(batch_size), 1)
        completed_fraction = (safe_epoch - 1) + (safe_batch_index / safe_total_batches)
        total_epoch_batches = safe_total_epochs * safe_total_batches
        completed_epoch_batches = ((safe_epoch - 1) * safe_total_batches) + safe_batch_index
        return {
            "current_batch": safe_batch_index,
            "total_batches": safe_total_batches,
            "current_step": safe_epoch,
            "total_steps": safe_total_epochs,
            "current_epoch": safe_epoch,
            "total_epochs": safe_total_epochs,
            "batch_size": safe_batch_size,
            "parallel_image_count": safe_batch_size,
            "completed_images": completed_epoch_batches,
            "target_image_count": total_epoch_batches,
            "progress_percent": round((completed_fraction / safe_total_epochs) * 100.0, 2),
            "mode": "defense_batches",
            "val_mAP": round(mAP, 3),
        }

    def _report_training_batch_progress(
        self,
        *,
        reporter: BaseReporter,
        epoch: int,
        total_epochs: int,
        batch_index: int,
        total_batches: int,
        batch_size: int,
        loss: float,
    ) -> None:
        progress = self._build_batch_progress(
            epoch=epoch,
            total_epochs=total_epochs,
            batch_index=batch_index,
            total_batches=total_batches,
            batch_size=batch_size,
        )
        global_step = ((max(int(epoch), 1) - 1) * max(int(total_batches), 1)) + max(int(batch_index), 1)
        reporter.report_step(
            step=global_step,
            loss=float(loss),
            perturbation=None,
            success_rate=None,
            extra={"progress": progress, "epoch": epoch, "batch_index": batch_index},
        )


def _reference_liw_schema(extra_fields: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    schema = dict(MLNCEnDefense.parameter_schema)
    schema.pop("para_norm", None)
    schema.pop("para_cos", None)
    schema.update(extra_fields)
    return schema


class _ReferenceEnsembleDefense(MLNCEnDefense):
    supported_model_names = {"mlgcn", "mlliw"}

    @staticmethod
    def _masked_bce_loss(output: torch.Tensor, target_bce: torch.Tensor, bce_mask: torch.Tensor) -> torch.Tensor:
        pixel_bce = F.binary_cross_entropy_with_logits(output, target_bce, reduction="none")
        return (pixel_bce * bce_mask).sum() / (bce_mask.sum() + 1e-8)

    @staticmethod
    def _skip_non_finite_loss(loss: torch.Tensor, *, reporter: BaseReporter, batch_idx: int) -> bool:
        if torch.isfinite(loss.detach()):
            return False
        reporter.log(f"Warning: non-finite defense loss at batch {batch_idx}; skipping this batch.")
        return True


@register_defense("ml_gpmr")
class MLGPMRDefense(_ReferenceEnsembleDefense):
    name = "ml_gpmr"
    display_name = "ML-GPMR"
    parameter_schema = _reference_liw_schema(
        {
            "div_weight": {"type": "float", "default": 0.1, "min": 0},
            "eq_weight": {"type": "float", "default": 10.0, "min": 0},
        }
    )

    def _train_epoch(
        self,
        *,
        model_list: list[nn.Module],
        optimizer_list: list[optim.Optimizer],
        train_loader: DataLoader[Any],
        device: torch.device,
        model_devices: list[torch.device] | None = None,
        model_num: int,
        para_norm: float,
        para_cos: float,
        div_weight: float = 0.1,
        eq_weight: float = 10.0,
        proj_weight: float = 0.5,
        entropy_weight: float = 2.0,
        det_weight: float = 0.5,
        reporter: BaseReporter,
        cancel_event: Any,
        epoch: int,
        total_epochs: int,
    ) -> float:
        del para_norm, para_cos, proj_weight, entropy_weight, det_weight
        for model in model_list:
            model.train()

        if model_devices is None:
            model_devices = [device for _ in model_list]
        aggregate_device = model_devices[0] if model_devices else device
        actual_model_num = len(model_list) or model_num

        total_loss = 0.0
        total_size = 0
        total_batches = self.get_loader_length(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            self._raise_if_cancelled(
                cancel_event,
                progress=self._build_batch_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    batch_size=1,
                ),
            )

            inputs, target = self.extract_inputs_and_target(batch)
            target_bce, _, _, bce_mask = self.prepare_multilabel_targets(target)
            batch_size = self.get_batch_size(inputs)

            for optimizer in optimizer_list:
                optimizer.zero_grad(set_to_none=True)

            feature_list: list[torch.Tensor] = []
            loss_list: list[torch.Tensor] = []
            for i, model in enumerate(model_list):
                model_device = model_devices[i]
                feature, inp = self.move_inputs_to_device(inputs, model_device)
                feature = feature.clone().detach()
                feature.requires_grad = True
                feature_list.append(feature)

                target_i = target_bce.to(model_device)
                bce_mask_i = bce_mask.to(model_device)
                if inp is not None:
                    output = model(feature, inp)
                else:
                    output = model(feature)
                loss_list.append(self._masked_bce_loss(output, target_i, bce_mask_i))

            avg_loss = self.mean_losses_on_device(loss_list, aggregate_device)
            x_grads = torch.autograd.grad(avg_loss, feature_list, retain_graph=True, create_graph=True)
            grads_on_device = [grad.to(aggregate_device) for grad in x_grads]

            div_sum = torch.zeros(grads_on_device[0].size(0), device=aggregate_device)
            for grad_a, grad_b in combinations(grads_on_device, 2):
                flat_a = grad_a.reshape(grad_a.size(0), -1)
                flat_b = grad_b.reshape(grad_b.size(0), -1)
                cosine_similarity = F.cosine_similarity(flat_a, flat_b, dim=1)
                div_sum = div_sum + (cosine_similarity + (1 / (actual_model_num - 1))).pow(2)
            div_loss = (2 / (actual_model_num * (actual_model_num - 1))) * div_sum.mean()

            grad_norms = [
                torch.norm(grad.reshape(grad.size(0), -1), p=2, dim=1)
                for grad in grads_on_device
            ]
            avg_norm = torch.zeros_like(grad_norms[0])
            for norm in grad_norms:
                avg_norm = avg_norm + norm
            avg_norm = avg_norm / actual_model_num

            eq_loss = torch.zeros((), device=aggregate_device)
            for norm in grad_norms:
                eq_loss = eq_loss + (norm - avg_norm).pow(2).mean()
            eq_loss = eq_loss / actual_model_num

            total_train_loss = avg_loss + div_weight * div_loss + eq_weight * eq_loss
            if self._skip_non_finite_loss(total_train_loss, reporter=reporter, batch_idx=batch_idx):
                continue

            total_loss += total_train_loss.item()
            total_size += batch_size
            total_train_loss.backward()

            for model in model_list:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            for optimizer in optimizer_list:
                optimizer.step()
            self._report_training_batch_progress(
                reporter=reporter,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_idx + 1,
                total_batches=total_batches,
                batch_size=batch_size,
                loss=total_train_loss.item(),
            )

        return total_loss / max(total_size, 1)


@register_defense("ml_gal")
class MLGALDefense(_ReferenceEnsembleDefense):
    name = "ml_gal"
    display_name = "ML-GAL"
    parameter_schema = _reference_liw_schema(
        {
            "proj_weight": {"type": "float", "default": 0.5, "min": 0},
        }
    )

    def _train_epoch(
        self,
        *,
        model_list: list[nn.Module],
        optimizer_list: list[optim.Optimizer],
        train_loader: DataLoader[Any],
        device: torch.device,
        model_devices: list[torch.device] | None = None,
        model_num: int,
        para_norm: float,
        para_cos: float,
        div_weight: float = 0.1,
        eq_weight: float = 10.0,
        proj_weight: float = 0.5,
        entropy_weight: float = 2.0,
        det_weight: float = 0.5,
        reporter: BaseReporter,
        cancel_event: Any,
        epoch: int,
        total_epochs: int,
    ) -> float:
        del para_norm, para_cos, div_weight, eq_weight, entropy_weight, det_weight
        for model in model_list:
            model.train()

        if model_devices is None:
            model_devices = [device for _ in model_list]
        aggregate_device = model_devices[0] if model_devices else device

        total_loss = 0.0
        total_size = 0
        total_batches = self.get_loader_length(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            self._raise_if_cancelled(
                cancel_event,
                progress=self._build_batch_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    batch_size=1,
                ),
            )

            inputs, target = self.extract_inputs_and_target(batch)
            target_bce, _, _, bce_mask = self.prepare_multilabel_targets(target)
            batch_size = self.get_batch_size(inputs)

            for optimizer in optimizer_list:
                optimizer.zero_grad(set_to_none=True)

            feature_list: list[torch.Tensor] = []
            loss_list: list[torch.Tensor] = []
            for i, model in enumerate(model_list):
                model_device = model_devices[i]
                feature, inp = self.move_inputs_to_device(inputs, model_device)
                feature = feature.clone().detach()
                feature.requires_grad = True
                feature_list.append(feature)

                target_i = target_bce.to(model_device)
                bce_mask_i = bce_mask.to(model_device)
                if inp is not None:
                    output = model(feature, inp)
                else:
                    output = model(feature)
                loss_list.append(self._masked_bce_loss(output, target_i, bce_mask_i))

            avg_loss = self.mean_losses_on_device(loss_list, aggregate_device)
            x_grads = torch.autograd.grad(avg_loss, feature_list, retain_graph=True, create_graph=True)
            grads_on_device = [grad.to(aggregate_device) for grad in x_grads]

            proj_sum = torch.zeros(grads_on_device[0].size(0), device=aggregate_device)
            for grad_a, grad_b in combinations(grads_on_device, 2):
                flat_a = grad_a.reshape(grad_a.size(0), -1)
                flat_b = grad_b.reshape(grad_b.size(0), -1)
                cosine_similarity = F.cosine_similarity(flat_a, flat_b, dim=1)
                proj_sum = proj_sum + torch.exp(cosine_similarity)
            proj_loss = torch.log(torch.clamp(proj_sum, min=1e-8)).mean()

            total_train_loss = avg_loss + proj_weight * proj_loss
            if self._skip_non_finite_loss(total_train_loss, reporter=reporter, batch_idx=batch_idx):
                continue

            total_loss += total_train_loss.item()
            total_size += batch_size
            total_train_loss.backward()

            for model in model_list:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            for optimizer in optimizer_list:
                optimizer.step()
            self._report_training_batch_progress(
                reporter=reporter,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_idx + 1,
                total_batches=total_batches,
                batch_size=batch_size,
                loss=total_train_loss.item(),
            )

        return total_loss / max(total_size, 1)


@register_defense("ml_adp")
class MLADPDefense(_ReferenceEnsembleDefense):
    name = "ml_adp"
    display_name = "ML-ADP"
    default_freeze_backbone = True
    parameter_schema = _reference_liw_schema(
        {
            "entropy_weight": {"type": "float", "default": 2.0, "min": 0},
            "det_weight": {"type": "float", "default": 0.5, "min": 0},
            "freeze_backbone": {
                "type": "bool",
                "default": True,
                "description": "冻结 ImageNet 骨干仅训练 GCN 头（与参考代码一致），防止熵项摧毁阈值校准。",
            },
            "base_loss": {
                "type": "str",
                "default": "bce",
                "description": "基础分类损失：bce 或 ranking（Zhang 参考代码的 0.5·instance_wise+label_wise 排序损失）。",
            },
        }
    )

    def _train_epoch(
        self,
        *,
        model_list: list[nn.Module],
        optimizer_list: list[optim.Optimizer],
        train_loader: DataLoader[Any],
        device: torch.device,
        model_devices: list[torch.device] | None = None,
        model_num: int,
        para_norm: float,
        para_cos: float,
        div_weight: float = 0.1,
        eq_weight: float = 10.0,
        proj_weight: float = 0.5,
        entropy_weight: float = 2.0,
        det_weight: float = 0.5,
        reporter: BaseReporter,
        cancel_event: Any,
        epoch: int,
        total_epochs: int,
    ) -> float:
        del para_norm, para_cos, div_weight, eq_weight, proj_weight
        for model in model_list:
            model.train()

        if model_devices is None:
            model_devices = [device for _ in model_list]
        aggregate_device = model_devices[0] if model_devices else device
        actual_model_num = len(model_list) or model_num

        total_loss = 0.0
        total_size = 0
        total_batches = self.get_loader_length(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            self._raise_if_cancelled(
                cancel_event,
                progress=self._build_batch_progress(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    batch_size=1,
                ),
            )

            inputs, target = self.extract_inputs_and_target(batch)
            target_bce, _, _, bce_mask = self.prepare_multilabel_targets(target)
            batch_size = self.get_batch_size(inputs)

            for optimizer in optimizer_list:
                optimizer.zero_grad(set_to_none=True)

            loss_list: list[torch.Tensor] = []
            probability_list: list[torch.Tensor] = []
            use_ranking_loss = getattr(self, "_base_loss", "bce") == "ranking"
            for i, model in enumerate(model_list):
                model_device = model_devices[i]
                feature, inp = self.move_inputs_to_device(inputs, model_device)
                target_i = target_bce.to(model_device)
                bce_mask_i = bce_mask.to(model_device)
                if inp is not None:
                    output = model(feature, inp)
                else:
                    output = model(feature)
                if use_ranking_loss:
                    # 与 Zhang 参考代码一致：排序损失直接作用于模型原始输出（logits，
                    # 参考实现 Inceptionv3Rank 的 sigmoid 被注释掉），logits 上
                    # exp(-(z_pos - z_neg)) 可形成无界间隔；EE/log_det 仍用 sigmoid 概率。
                    y_rank = target_i - (bce_mask_i - target_i)  # 正类=1，负类=-1，未知=0
                    instance_loss = _ranking_instance_wise_loss(output, y_rank)
                    label_loss = _ranking_instance_wise_loss(output.transpose(0, 1), y_rank.transpose(0, 1))
                    loss_list.append(0.5 * instance_loss + label_loss)
                else:
                    loss_list.append(self._masked_bce_loss(output, target_i, bce_mask_i))
                probability_list.append(torch.sigmoid(output).to(aggregate_device).clamp(1e-8, 1.0 - 1e-8))

            avg_loss = self.mean_losses_on_device(loss_list, aggregate_device)
            probabilities = torch.cat(probability_list, dim=1)
            class_num = int(target_bce.size(1))
            entropy_loss = ensemble_entropy(probabilities, class_num=class_num, model_num=actual_model_num).mean()
            det_loss = adp_log_det(
                target_bce.to(aggregate_device),
                probabilities,
                model_num=actual_model_num,
                class_num=class_num,
                mask=bce_mask.to(aggregate_device),
            ).mean()

            total_train_loss = avg_loss - entropy_weight * entropy_loss - det_weight * det_loss
            if self._skip_non_finite_loss(total_train_loss, reporter=reporter, batch_idx=batch_idx):
                continue

            total_loss += total_train_loss.item()
            total_size += batch_size
            total_train_loss.backward()

            for model in model_list:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            for optimizer in optimizer_list:
                optimizer.step()
            self._report_training_batch_progress(
                reporter=reporter,
                epoch=epoch,
                total_epochs=total_epochs,
                batch_index=batch_idx + 1,
                total_batches=total_batches,
                batch_size=batch_size,
                loss=total_train_loss.item(),
            )

        return total_loss / max(total_size, 1)


class _EnsembleModel(nn.Module):
    """多成员集成模型：输出为各成员 logits 的均值（与防御评估口径一致）。"""

    def __init__(self, members: list[nn.Module]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x: torch.Tensor, inp: torch.Tensor | None = None) -> torch.Tensor:
        outputs = [
            member(x, inp) if inp is not None else member(x)
            for member in self.members
        ]
        return torch.stack(outputs, dim=0).mean(dim=0)
