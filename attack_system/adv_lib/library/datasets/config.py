"""Catalog definitions for supported multi-label datasets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adv_lib.core.exceptions import DatasetConfigError
from adv_lib.library.models.config import DATASET_NUM_CLASSES, normalize_dataset_name
from adv_lib.library.resource_catalog import (
    format_path_template,
    load_resource_catalog,
    resolve_catalog_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ASSET_ROOT = Path(
    os.environ.get("ATTACK_SYSTEM_DATASET_ROOT")
    or PROJECT_ROOT / "dataset_assets"
).expanduser()
SUPPORTED_DATASET_NAMES = frozenset(DATASET_NUM_CLASSES.keys())


@dataclass(frozen=True, slots=True)
class DatasetVariantConfig:
    """Describes one supported dataset variant."""

    dataset_name: str
    dataset_type: str
    num_classes: int
    root: Path
    default_split: str
    images_dir_template: str | None = None
    adv_images_dir_template: str | None = None
    annotation_csv_template: str | None = None
    annotation_json_template: str | None = None
    category_json_template: str | None = None
    labels_dir_candidate_templates: tuple[str, ...] = ()

    def resolve_path_template(self, template: str, *, split: str) -> Path:
        """Resolve a configured dataset path relative to this dataset root."""

        formatted = format_path_template(
            template,
            dataset_name=self.dataset_name,
            split=split,
        )
        return resolve_catalog_path(formatted, base_dir=self.root)


def build_default_dataset_catalog(
    asset_root: Path | str | None = None,
    resource_catalog_path: Path | str | None = None,
) -> dict[str, DatasetVariantConfig]:
    """Build a dataset catalog rooted at the configured dataset directory."""

    resolved_root = (
        Path(asset_root).expanduser().resolve()
        if asset_root
        else DEFAULT_DATASET_ASSET_ROOT.resolve()
    )
    split_defaults = {
        "voc2007": "test",
        "voc2012": "val",
        "nuswide": "val",
        "coco": "val",
    }
    catalog: dict[str, DatasetVariantConfig] = {}
    for dataset_name, num_classes in DATASET_NUM_CLASSES.items():
        root = resolved_root / dataset_name
        dataset_type = _default_dataset_type(dataset_name)
        catalog[dataset_name] = DatasetVariantConfig(
            dataset_name=dataset_name,
            dataset_type=dataset_type,
            num_classes=num_classes,
            root=root,
            default_split=split_defaults[dataset_name],
            **_default_dataset_path_templates(dataset_name=dataset_name, dataset_type=dataset_type),
        )
    return _apply_resource_catalog_overrides(
        catalog=catalog,
        resource_catalog_path=resource_catalog_path,
    )


def _default_dataset_type(dataset_name: str) -> str:
    if dataset_name in {"voc2007", "voc2012"}:
        return "voc"
    return dataset_name


def _default_dataset_path_templates(*, dataset_name: str, dataset_type: str) -> dict[str, Any]:
    if dataset_type == "voc":
        dataset_code = "VOC2007" if dataset_name == "voc2007" else "VOC2012"
        return {
            "images_dir_template": "files/JPEGImages",
            "annotation_csv_template": "classification_{split}.csv",
            "labels_dir_candidate_templates": (
                f"VOCdevkit/{dataset_code}/ImageSets/Main",
                f"../VOCdevkit/{dataset_code}/ImageSets/Main",
            ),
        }
    if dataset_type == "nuswide":
        return {
            "images_dir_template": "images",
            "annotation_csv_template": "nus_wide_data_{split}.csv",
        }
    if dataset_type == "coco":
        return {
            "images_dir_template": "{split}2014",
            "adv_images_dir_template": "{split}",
            "annotation_json_template": "{split}_anno.json",
            "category_json_template": "category.json",
        }
    return {}


def _apply_resource_catalog_overrides(
    *,
    catalog: dict[str, DatasetVariantConfig],
    resource_catalog_path: Path | str | None,
) -> dict[str, DatasetVariantConfig]:
    resource_catalog = load_resource_catalog(resource_catalog_path)
    if resource_catalog is None:
        return catalog

    raw_datasets = resource_catalog.data.get("datasets", {})
    if not isinstance(raw_datasets, dict):
        raise DatasetConfigError("resource catalog 中的 datasets 必须是对象。")

    for raw_dataset_name, raw_config in raw_datasets.items():
        dataset_name = normalize_dataset_name(str(raw_dataset_name))
        if not isinstance(raw_config, dict):
            raise DatasetConfigError(
                "resource catalog 中每个 dataset 条目必须是对象。",
                details={"dataset_name": dataset_name},
            )
        existing = catalog.get(dataset_name)
        catalog[dataset_name] = _build_catalog_dataset_variant(
            dataset_name=dataset_name,
            raw_config=raw_config,
            existing=existing,
            catalog_base_dir=resource_catalog.base_dir,
        )

    return catalog


def _build_catalog_dataset_variant(
    *,
    dataset_name: str,
    raw_config: dict[str, Any],
    existing: DatasetVariantConfig | None,
    catalog_base_dir: Path,
) -> DatasetVariantConfig:
    raw_root = raw_config.get("root")
    if raw_root is None:
        if existing is None:
            raise DatasetConfigError(
                "resource catalog dataset 条目缺少 root。",
                details={"dataset_name": dataset_name},
            )
        root = existing.root
    else:
        root = resolve_catalog_path(raw_root, base_dir=catalog_base_dir)

    raw_num_classes = raw_config.get(
        "num_classes",
        existing.num_classes if existing is not None else DATASET_NUM_CLASSES.get(dataset_name),
    )
    if raw_num_classes is None:
        raise DatasetConfigError(
            "resource catalog dataset 条目缺少 num_classes。",
            details={"dataset_name": dataset_name},
        )

    dataset_type = str(raw_config.get("type", existing.dataset_type if existing is not None else dataset_name)).lower()
    labels_dir_candidates = raw_config.get(
        "labels_dir_candidates",
        existing.labels_dir_candidate_templates if existing is not None else (),
    )
    if not isinstance(labels_dir_candidates, (list, tuple)):
        raise DatasetConfigError(
            "resource catalog dataset 的 labels_dir_candidates 必须是数组。",
            details={"dataset_name": dataset_name},
        )

    return DatasetVariantConfig(
        dataset_name=dataset_name,
        dataset_type=dataset_type,
        num_classes=int(raw_num_classes),
        root=root,
        default_split=str(raw_config.get("default_split", existing.default_split if existing is not None else "val")),
        images_dir_template=_coalesce_path_template(raw_config, "images_dir", existing, "images_dir_template"),
        adv_images_dir_template=_coalesce_path_template(raw_config, "adv_images_dir", existing, "adv_images_dir_template"),
        annotation_csv_template=_coalesce_path_template(raw_config, "annotation_csv", existing, "annotation_csv_template"),
        annotation_json_template=_coalesce_path_template(raw_config, "annotation_json", existing, "annotation_json_template"),
        category_json_template=_coalesce_path_template(raw_config, "category_json", existing, "category_json_template"),
        labels_dir_candidate_templates=tuple(str(path) for path in labels_dir_candidates),
    )


def _coalesce_path_template(
    raw_config: dict[str, Any],
    raw_key: str,
    existing: DatasetVariantConfig | None,
    field_name: str,
) -> str | None:
    value = raw_config.get(raw_key)
    if value is not None:
        return str(value)
    if existing is None:
        return None
    return getattr(existing, field_name)


def get_dataset_variant_config(
    *,
    dataset_name: str,
    catalog: dict[str, DatasetVariantConfig] | None = None,
) -> DatasetVariantConfig:
    """Resolve the requested dataset variant from the catalog."""

    normalized_dataset_name = normalize_dataset_name(dataset_name)
    resolved_catalog = catalog or build_default_dataset_catalog()
    variant = resolved_catalog.get(normalized_dataset_name)
    if variant is None:
        raise DatasetConfigError(
            f"Unsupported dataset_name '{dataset_name}'.",
            details={
                "dataset_name": normalized_dataset_name,
                "supported_datasets": sorted(resolved_catalog.keys()),
            },
        )
    return variant
