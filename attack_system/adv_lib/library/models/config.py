"""Catalog definitions for built-in model variants and assets."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from adv_lib.core.exceptions import ModelConfigError, UnsupportedModelError
from adv_lib.library.resource_catalog import load_resource_catalog, resolve_catalog_path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_ASSET_ROOT = Path(
    os.environ.get("ATTACK_SYSTEM_MODEL_ROOT")
    or PROJECT_ROOT / "model_assets"
).expanduser()
DEFAULT_MODEL_DATA_ROOT = Path(
    os.environ.get("ATTACK_SYSTEM_MODEL_DATA_ROOT")
    or PROJECT_ROOT / "dataset_assets"
).expanduser()
DEFAULT_INPUT_SIZE = (448, 448)
DEFAULT_CLIP_BOUNDS = (0.0, 1.0)
DEFAULT_THRESHOLD = 0.5

DATASET_NUM_CLASSES = {
    "voc2007": 20,
    "voc2012": 20,
    "nuswide": 81,
    "coco": 80,
}
SUPPORTED_MODEL_NAMES = frozenset({"mlgcn", "mlliw"})


def normalize_model_name(model_name: str) -> str:
    """Normalize model names before catalog lookup."""

    return model_name.strip().lower()


def normalize_dataset_name(dataset_name: str) -> str:
    """Normalize dataset names before catalog lookup."""

    return dataset_name.strip().lower()


@dataclass(frozen=True, slots=True)
class ModelVariantConfig:
    """Describes one built-in model and dataset pairing."""

    model_name: str
    dataset_name: str
    num_classes: int
    builtin_checkpoint_path: Path
    input_size: tuple[int, int] = DEFAULT_INPUT_SIZE
    clip_bounds: tuple[float, float] = DEFAULT_CLIP_BOUNDS
    threshold: float = DEFAULT_THRESHOLD
    graph_threshold: float = 0.4
    adj_path: Path | None = None
    word_vec_path: Path | None = None

    def resolve_checkpoint_path(self, checkpoint_path: str | None) -> tuple[Path, str]:
        """Resolve user-provided or built-in weights in a consistent order."""

        if checkpoint_path:
            return Path(checkpoint_path).expanduser().resolve(), "user"
        return self.builtin_checkpoint_path, "builtin"


def build_default_catalog(
    asset_root: Path | str | None = None,
    resource_catalog_path: Path | str | None = None,
) -> dict[tuple[str, str], ModelVariantConfig]:
    """Build the default model catalog rooted at the configured checkpoint directory."""

    uses_custom_asset_root = asset_root is not None
    root = Path(asset_root).expanduser().resolve() if uses_custom_asset_root else DEFAULT_MODEL_ASSET_ROOT.resolve()
    data_root = DEFAULT_MODEL_DATA_ROOT.resolve()
    catalog: dict[tuple[str, str], ModelVariantConfig] = {}

    for dataset_name, num_classes in DATASET_NUM_CLASSES.items():
        mlgcn_root = root / "mlgcn" / dataset_name
        mlgcn_data_root = data_root / dataset_name
        mlgcn_adj_path = mlgcn_root / "adj.pkl" if uses_custom_asset_root else mlgcn_data_root / f"{dataset_name}_adj.pkl"
        mlgcn_word_vec_path = (
            mlgcn_root / "glove_word2vec.pkl" if uses_custom_asset_root else mlgcn_data_root / "glove_word2vec.pkl"
        )
        catalog[("mlgcn", dataset_name)] = ModelVariantConfig(
            model_name="mlgcn",
            dataset_name=dataset_name,
            num_classes=num_classes,
            builtin_checkpoint_path=mlgcn_root / "model_best.pth.tar",
            input_size=DEFAULT_INPUT_SIZE,
            clip_bounds=DEFAULT_CLIP_BOUNDS,
            threshold=DEFAULT_THRESHOLD,
            adj_path=mlgcn_adj_path,
            word_vec_path=mlgcn_word_vec_path,
        )

        mlliw_root = root / "mlliw" / dataset_name
        catalog[("mlliw", dataset_name)] = ModelVariantConfig(
            model_name="mlliw",
            dataset_name=dataset_name,
            num_classes=num_classes,
            builtin_checkpoint_path=mlliw_root / "model_best.pth.tar",
            input_size=DEFAULT_INPUT_SIZE,
            clip_bounds=DEFAULT_CLIP_BOUNDS,
            threshold=DEFAULT_THRESHOLD,
        )

    return _apply_resource_catalog_overrides(
        catalog=catalog,
        resource_catalog_path=resource_catalog_path,
    )


def _apply_resource_catalog_overrides(
    *,
    catalog: dict[tuple[str, str], ModelVariantConfig],
    resource_catalog_path: Path | str | None,
) -> dict[tuple[str, str], ModelVariantConfig]:
    resource_catalog = load_resource_catalog(resource_catalog_path)
    if resource_catalog is None:
        return catalog

    raw_models = resource_catalog.data.get("models", {})
    if not isinstance(raw_models, dict):
        raise ModelConfigError("resource catalog 中的 models 必须是对象。")

    for raw_model_name, raw_datasets in raw_models.items():
        model_name = normalize_model_name(str(raw_model_name))
        if not isinstance(raw_datasets, dict):
            raise ModelConfigError(
                "resource catalog 中每个 model 条目必须是对象。",
                details={"model_name": model_name},
            )
        for raw_dataset_name, raw_config in raw_datasets.items():
            dataset_name = normalize_dataset_name(str(raw_dataset_name))
            if not isinstance(raw_config, dict):
                raise ModelConfigError(
                    "resource catalog 中每个 model/dataset 条目必须是对象。",
                    details={"model_name": model_name, "dataset_name": dataset_name},
                )
            existing = catalog.get((model_name, dataset_name))
            catalog[(model_name, dataset_name)] = _build_catalog_model_variant(
                model_name=model_name,
                dataset_name=dataset_name,
                raw_config=raw_config,
                existing=existing,
                catalog_base_dir=resource_catalog.base_dir,
            )

    return catalog


def _build_catalog_model_variant(
    *,
    model_name: str,
    dataset_name: str,
    raw_config: dict[str, Any],
    existing: ModelVariantConfig | None,
    catalog_base_dir: Path,
) -> ModelVariantConfig:
    raw_num_classes = raw_config.get(
        "num_classes",
        existing.num_classes if existing is not None else DATASET_NUM_CLASSES.get(dataset_name),
    )
    if raw_num_classes is None:
        raise ModelConfigError(
            "resource catalog model 条目缺少 num_classes。",
            details={"model_name": model_name, "dataset_name": dataset_name},
        )
    num_classes = int(raw_num_classes)

    raw_checkpoint = raw_config.get("checkpoint", raw_config.get("checkpoint_path"))
    if raw_checkpoint is None:
        if existing is None:
            raise ModelConfigError(
                "resource catalog model 条目缺少 checkpoint。",
                details={"model_name": model_name, "dataset_name": dataset_name},
            )
        checkpoint_path = existing.builtin_checkpoint_path
    else:
        checkpoint_path = resolve_catalog_path(raw_checkpoint, base_dir=catalog_base_dir)

    raw_adj = raw_config.get("adj", raw_config.get("adj_path"))
    raw_word_vec = raw_config.get("word_vec", raw_config.get("word_vec_path"))
    adj_path = (
        resolve_catalog_path(raw_adj, base_dir=catalog_base_dir)
        if raw_adj is not None
        else existing.adj_path if existing is not None else None
    )
    word_vec_path = (
        resolve_catalog_path(raw_word_vec, base_dir=catalog_base_dir)
        if raw_word_vec is not None
        else existing.word_vec_path if existing is not None else None
    )

    if existing is not None:
        return replace(
            existing,
            num_classes=num_classes,
            builtin_checkpoint_path=checkpoint_path,
            adj_path=adj_path,
            word_vec_path=word_vec_path,
        )

    return ModelVariantConfig(
        model_name=model_name,
        dataset_name=dataset_name,
        num_classes=num_classes,
        builtin_checkpoint_path=checkpoint_path,
        adj_path=adj_path,
        word_vec_path=word_vec_path,
    )


def get_model_variant_config(
    *,
    model_name: str,
    dataset_name: str,
    catalog: dict[tuple[str, str], ModelVariantConfig] | None = None,
) -> ModelVariantConfig:
    """Resolve a model variant or raise a stage-two configuration error."""

    normalized_model_name = normalize_model_name(model_name)
    normalized_dataset_name = normalize_dataset_name(dataset_name)

    if normalized_model_name not in SUPPORTED_MODEL_NAMES:
        raise UnsupportedModelError(
            f"Unsupported model_name '{model_name}'.",
            details={"supported_models": sorted(SUPPORTED_MODEL_NAMES)},
        )

    resolved_catalog = catalog or build_default_catalog()
    variant = resolved_catalog.get((normalized_model_name, normalized_dataset_name))
    if variant is None:
        supported_datasets = sorted(
            dataset
            for (registered_model, dataset) in resolved_catalog
            if registered_model == normalized_model_name
        )
        raise ModelConfigError(
            f"Unsupported dataset_name '{dataset_name}' for model '{model_name}'.",
            details={
                "model_name": normalized_model_name,
                "dataset_name": normalized_dataset_name,
                "supported_datasets": supported_datasets,
            },
        )

    return variant
