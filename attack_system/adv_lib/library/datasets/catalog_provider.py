"""Catalog-backed dataset provider for stage-three data integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from adv_lib.core.constants import (
    DEFAULT_AUGMENTATION_LABEL_INDEX,
    DEFAULT_REDUCTION_LABEL_INDEX,
    TARGETED,
    TARGET_STRATEGY_HIDE_SINGLE,
    TARGET_STRATEGY_LABEL_AUGMENTATION,
    TARGET_STRATEGY_LABEL_REDUCTION,
    TARGET_STRATEGY_RANDOM_FLIP,
    TARGET_STRATEGY_SINGLE_HIDE_RANDOM,
)
from adv_lib.core.exceptions import DatasetAssetNotFoundError, DatasetConfigError
from adv_lib.library.datasets.coco_adapter import COCOMultiLabelDataset
from adv_lib.library.datasets.config import (
    DEFAULT_DATASET_ASSET_ROOT,
    DatasetVariantConfig,
    build_default_dataset_catalog,
    get_dataset_variant_config,
)
from adv_lib.library.datasets.nuswide_adapter import NUSWideDataset
from adv_lib.library.datasets.voc_adapter import OBJECT_CATEGORIES, VocClassificationDataset
from adv_lib.library.models.config import normalize_dataset_name
from adv_lib.library.providers.base_dataset_provider import BaseDatasetProvider
from adv_lib.library.providers.registry import register_dataset_provider
from adv_lib.schemas.attack_request import AttackRequest


def _ensure_path_exists(path: Path, *, label: str, dataset_name: str) -> None:
    if path.exists():
        return
    raise DatasetAssetNotFoundError(
        f"数据集 '{dataset_name}' 缺少必需资源：{label}。",
        details={
            "dataset_name": dataset_name,
            "path": str(path),
            "asset_label": label,
        },
    )


def _resolve_required_dataset_path(
    config: DatasetVariantConfig,
    *,
    template: str | None,
    split: str,
    label: str,
) -> Path:
    if template is None:
        raise DatasetConfigError(
            f"数据集 '{config.dataset_name}' 缺少路径配置：{label}。",
            details={"dataset_name": config.dataset_name, "asset_label": label},
        )
    return config.resolve_path_template(template, split=split)


def _collate_multilabel_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str]],
) -> dict[str, torch.Tensor | list[str]]:
    inputs, labels, paths = zip(*batch)
    return {
        "inputs": torch.stack(inputs, dim=0),
        "labels": torch.stack(labels, dim=0),
        "paths": list(paths),
    }


@register_dataset_provider("catalog")
class CatalogDatasetProvider(BaseDatasetProvider):
    """Resolve multi-label datasets from a fixed local catalog."""

    def __init__(
        self,
        *,
        asset_root: Path | str | None = None,
        catalog: dict[str, DatasetVariantConfig] | None = None,
        default_batch_size: int = 4,
        default_num_workers: int = 0,
    ) -> None:
        self.asset_root = (
            Path(asset_root).expanduser().resolve()
            if asset_root
            else DEFAULT_DATASET_ASSET_ROOT
        )
        self.catalog = catalog or build_default_dataset_catalog(self.asset_root)
        self.default_batch_size = default_batch_size
        self.default_num_workers = default_num_workers
        self._iterators: dict[tuple[str, str, int, tuple[int, int]], Any] = {}

    def get_dataloader(
        self,
        *,
        dataset_name: str,
        batch_size: int,
        request: AttackRequest | None = None,
    ) -> DataLoader:
        normalized_dataset_name = normalize_dataset_name(dataset_name)
        config = get_dataset_variant_config(
            dataset_name=normalized_dataset_name,
            catalog=self.catalog,
        )
        if request is None:
            raise DatasetConfigError("加载真实数据集时必须提供 request 参数。")

        split = self._resolve_split_value(request=request, config=config)
        transform = self._build_transform(request)
        dataset = self._build_dataset(config=config, split=split, transform=transform)
        dataset = self._apply_sample_selection(dataset=dataset, request=request)
        num_workers = int(request.extra_params.get("num_workers", self.default_num_workers))
        shuffle = bool(request.extra_params.get("shuffle", False))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=max(0, num_workers),
            collate_fn=_collate_multilabel_batch,
        )

    def get_batch(self, *, request: AttackRequest) -> dict[str, Any]:
        dataset_name = request.dataset_name or ""
        normalized_dataset_name = normalize_dataset_name(dataset_name)
        config = get_dataset_variant_config(
            dataset_name=normalized_dataset_name,
            catalog=self.catalog,
        )
        batch_size = int(request.extra_params.get("batch_size", self.default_batch_size))
        split = self._resolve_split_value(request=request, config=config)
        sample_count = request.extra_params.get("sample_count")
        key = (
            normalized_dataset_name,
            split,
            batch_size,
            tuple(request.input_size),
            sample_count,
            request.seed,
        )

        if key not in self._iterators:
            dataloader = self.get_dataloader(
                dataset_name=normalized_dataset_name,
                batch_size=batch_size,
                request=request,
            )
            self._iterators[key] = iter(dataloader)

        iterator = self._iterators[key]
        try:
            batch = next(iterator)
        except StopIteration:
            dataloader = self.get_dataloader(
                dataset_name=normalized_dataset_name,
                batch_size=batch_size,
                request=request,
            )
            iterator = iter(dataloader)
            self._iterators[key] = iterator
            batch = next(iterator)

        labels = batch["labels"].to(torch.float32)
        # Final guard: ensure targets are multi-hot in {0, 1}.
        batch["labels"] = (labels > 0).to(torch.float32)
        return batch

    def _apply_sample_selection(
        self,
        *,
        dataset: Dataset,
        request: AttackRequest,
    ) -> Dataset:
        dataset_size = len(dataset)
        request.extra_params["_resolved_dataset_size"] = dataset_size

        qualifying_indices = self._resolve_qualifying_indices(dataset=dataset, request=request)
        if qualifying_indices is not None:
            request.extra_params["_qualifying_sample_count"] = len(qualifying_indices)
            if not qualifying_indices:
                raise DatasetConfigError(
                    "没有满足目标策略样本条件的图片（隐藏单标签/随机翻转需要至少两个正标签，"
                    "类别减少需要样本包含指定标签，类别增加需要样本不包含指定标签）。"
                )

        raw_sample_count = request.extra_params.get("sample_count")
        if raw_sample_count is None:
            if qualifying_indices is None:
                request.extra_params["_resolved_sample_count"] = dataset_size
                return dataset
            request.extra_params["_resolved_sample_count"] = len(qualifying_indices)
            return Subset(dataset, qualifying_indices)

        sample_count = int(raw_sample_count)
        if sample_count <= 0:
            raise DatasetConfigError("sample_count 必须大于 0。")

        pool = qualifying_indices if qualifying_indices is not None else list(range(dataset_size))
        if request.extra_params.get("require_clean_correct"):
            # 干净正确性过滤模式：提供全部合格样本（种子打乱顺序），
            # 由引擎攻击到 sample_count 个"模型可正确分类"的样本为止。
            generator: torch.Generator | None = None
            if request.seed is not None:
                generator = torch.Generator().manual_seed(int(request.seed))
            order = torch.randperm(len(pool), generator=generator).tolist()
            request.extra_params["_resolved_sample_count"] = min(sample_count, len(pool))
            return Subset(dataset, [pool[i] for i in order])
        if sample_count >= len(pool):
            request.extra_params["_resolved_sample_count"] = len(pool)
            return Subset(dataset, pool) if qualifying_indices is not None else dataset

        generator: torch.Generator | None = None
        if request.seed is not None:
            generator = torch.Generator().manual_seed(int(request.seed))
        indices = torch.randperm(len(pool), generator=generator).tolist()
        selected_indices = [pool[i] for i in indices[:sample_count]]
        request.extra_params["_resolved_sample_count"] = sample_count
        return Subset(dataset, selected_indices)

    @staticmethod
    def _dataset_label_matrix(dataset: Dataset) -> torch.Tensor | None:
        """Return an (N, C) binary label matrix without loading images."""

        records = getattr(dataset, "records", None)  # VOC: list[(name, tensor)]
        if records:
            return torch.stack([(labels > 0).to(torch.float32) for _, labels in records])
        images = getattr(dataset, "images", None)  # NUS-WIDE: list[(name, tensor)]
        if images and isinstance(images[0], tuple):
            return torch.stack([(labels > 0).to(torch.float32) for _, labels in images])
        samples = getattr(dataset, "samples", None)  # COCO: list[dict]
        num_classes = getattr(dataset, "num_classes", None)
        if samples and num_classes:
            matrix = torch.zeros(len(samples), int(num_classes), dtype=torch.float32)
            for row, sample in enumerate(samples):
                for label_index in sample.get("labels", []):
                    matrix[row, int(label_index)] = 1.0
            return matrix
        return None

    def _resolve_qualifying_indices(
        self,
        *,
        dataset: Dataset,
        request: AttackRequest,
    ) -> list[int] | None:
        """Filter sample indices by the target-strategy sample requirements."""

        if request.attack_mode != TARGETED:
            return None
        strategy = str(request.extra_params.get("target_strategy") or "").strip()
        needs_labels = {
            TARGET_STRATEGY_HIDE_SINGLE,
            TARGET_STRATEGY_SINGLE_HIDE_RANDOM,
            TARGET_STRATEGY_RANDOM_FLIP,
            TARGET_STRATEGY_LABEL_REDUCTION,
            TARGET_STRATEGY_LABEL_AUGMENTATION,
        }
        if strategy not in needs_labels:
            return None
        matrix = self._dataset_label_matrix(dataset)
        if matrix is None:
            return None
        positives = matrix.sum(dim=1)
        if strategy in {TARGET_STRATEGY_HIDE_SINGLE, TARGET_STRATEGY_SINGLE_HIDE_RANDOM}:
            mask = positives >= 2
        elif strategy == TARGET_STRATEGY_RANDOM_FLIP:
            mask = (positives >= 2) & (positives <= matrix.shape[1] - 1)
        else:
            default_index = (
                DEFAULT_REDUCTION_LABEL_INDEX
                if strategy == TARGET_STRATEGY_LABEL_REDUCTION
                else DEFAULT_AUGMENTATION_LABEL_INDEX
            )
            raw_index = request.extra_params.get("target_label_index")
            label_index = default_index if raw_index in (None, "") else int(raw_index)
            if not 0 <= label_index < matrix.shape[1]:
                raise DatasetConfigError(
                    f"指定的目标标签索引 {label_index} 超出范围（数据集共 {matrix.shape[1]} 类）。"
                )
            if strategy == TARGET_STRATEGY_LABEL_REDUCTION:
                mask = matrix[:, label_index] > 0.5
            else:
                mask = matrix[:, label_index] <= 0.5
        return torch.nonzero(mask, as_tuple=False).flatten().tolist()

    def _resolve_split_value(
        self,
        *,
        request: AttackRequest,
        config: DatasetVariantConfig,
    ) -> str:
        raw_split = request.extra_params.get("dataset_split")
        if raw_split is None:
            return config.default_split
        split = str(raw_split).strip()
        if not split or split.lower() == "none":
            return config.default_split
        return split

    def _build_transform(self, request: AttackRequest) -> transforms.Compose:
        mean = tuple(request.extra_params.get("dataset_normalize_mean", (0.0, 0.0, 0.0)))
        std = tuple(request.extra_params.get("dataset_normalize_std", (1.0, 1.0, 1.0)))
        if len(mean) != 3 or len(std) != 3:
            raise DatasetConfigError("dataset_normalize_mean 和 dataset_normalize_std 都必须各包含 3 个值。")
        return transforms.Compose(
            [
                transforms.Resize(tuple(request.input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def _build_dataset(
        self,
        *,
        config: DatasetVariantConfig,
        split: str,
        transform: transforms.Compose,
    ):
        root = config.root
        dataset_name = config.dataset_name

        if config.dataset_type == "voc":
            image_dir = _resolve_required_dataset_path(
                config,
                template=config.images_dir_template,
                split=split,
                label="images_dir",
            )
            csv_path = _resolve_required_dataset_path(
                config,
                template=config.annotation_csv_template,
                split=split,
                label="annotation_csv",
            )
            labels_dir_candidates = [
                config.resolve_path_template(template, split=split)
                for template in config.labels_dir_candidate_templates
            ]
            self._validate_voc_assets(
                root=root,
                split=split,
                dataset_name=dataset_name,
                image_dir=image_dir,
                csv_path=csv_path,
                labels_dir_candidates=labels_dir_candidates,
            )
            dataset = VocClassificationDataset(
                root=root,
                dataset_name=dataset_name,
                split=split,
                transform=transform,
                image_dir=image_dir,
                csv_path=csv_path,
                labels_dir_candidates=labels_dir_candidates,
            )
            return dataset

        if config.dataset_type == "nuswide":
            annotation_csv_path = _resolve_required_dataset_path(
                config,
                template=config.annotation_csv_template,
                split=split,
                label="annotation_csv",
            )
            image_dir = _resolve_required_dataset_path(
                config,
                template=config.images_dir_template,
                split=split,
                label="images_dir",
            )
            _ensure_path_exists(annotation_csv_path, label="annotation_csv", dataset_name=dataset_name)
            _ensure_path_exists(image_dir, label="images_dir", dataset_name=dataset_name)
            return NUSWideDataset(
                root=root,
                split=split,
                transform=transform,
                annotation_csv_path=annotation_csv_path,
                image_dir=image_dir,
            )

        if config.dataset_type == "coco":
            annotation_json_path = _resolve_required_dataset_path(
                config,
                template=config.annotation_json_template,
                split=split,
                label="annotation_json",
            )
            category_json_path = _resolve_required_dataset_path(
                config,
                template=config.category_json_template,
                split=split,
                label="category_json",
            )
            image_template = (
                config.adv_images_dir_template
                if "adv" in split and config.adv_images_dir_template is not None
                else config.images_dir_template
            )
            image_dir = _resolve_required_dataset_path(
                config,
                template=image_template,
                split=split,
                label="images_dir",
            )
            _ensure_path_exists(annotation_json_path, label="annotation_json", dataset_name=dataset_name)
            _ensure_path_exists(category_json_path, label="category_json", dataset_name=dataset_name)
            _ensure_path_exists(image_dir, label="images_dir", dataset_name=dataset_name)
            return COCOMultiLabelDataset(
                root=root,
                split=split,
                transform=transform,
                annotation_json_path=annotation_json_path,
                category_json_path=category_json_path,
                image_dir=image_dir,
            )

        raise DatasetConfigError(
            f"不支持的数据集名称 dataset_name：'{dataset_name}'。",
            details={"dataset_name": dataset_name},
        )

    def _validate_voc_assets(
        self,
        *,
        root: Path,
        split: str,
        dataset_name: str,
        image_dir: Path,
        csv_path: Path,
        labels_dir_candidates: list[Path],
    ) -> None:
        _ensure_path_exists(image_dir, label="images_dir", dataset_name=dataset_name)
        if csv_path.exists():
            return
        if any(path.exists() for path in labels_dir_candidates):
            return
        raise DatasetAssetNotFoundError(
            f"数据集 '{dataset_name}' 缺少 VOC 标签文件。",
            details={
                "dataset_name": dataset_name,
                "expected_csv": str(csv_path),
                "expected_labels_dir_candidates": [str(path) for path in labels_dir_candidates],
                "num_classes": len(OBJECT_CATEGORIES),
            },
        )

