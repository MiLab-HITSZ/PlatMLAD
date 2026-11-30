"""Catalog-backed real model provider for stage-two model integration."""

from __future__ import annotations

from pathlib import Path

from adv_lib.core.exceptions import ModelAssetNotFoundError, ModelConfigError
from adv_lib.core.types import ModelBundle
from adv_lib.library.models.config import (
    DEFAULT_MODEL_ASSET_ROOT,
    ModelVariantConfig,
    build_default_catalog,
    get_model_variant_config,
)
from adv_lib.library.models.mlgcn_adapter import load_mlgcn_model
from adv_lib.library.models.mlliw_adapter import load_mlliw_model
from adv_lib.library.providers.base_model_provider import BaseModelProvider
from adv_lib.library.providers.registry import register_model_provider
from adv_lib.schemas.attack_request import AttackRequest


def _ensure_asset_exists(path: Path, *, asset_label: str, config: ModelVariantConfig) -> None:
    if path.exists():
        return
    raise ModelAssetNotFoundError(
        f"模型 '{config.model_name}' 在数据集 '{config.dataset_name}' 下缺少必需资源：{asset_label}。",
        details={
            "asset_label": asset_label,
            "path": str(path),
            "model_name": config.model_name,
            "dataset_name": config.dataset_name,
        },
    )


@register_model_provider("catalog")
class CatalogModelProvider(BaseModelProvider):
    """Load built-in or user-supplied checkpoints from the model catalog."""

    def __init__(
        self,
        *,
        asset_root: Path | str | None = None,
        catalog: dict[tuple[str, str], ModelVariantConfig] | None = None,
    ) -> None:
        self.asset_root = Path(asset_root).expanduser().resolve() if asset_root else DEFAULT_MODEL_ASSET_ROOT
        self.catalog = catalog or build_default_catalog(asset_root)

    def get_model_bundle(self, *, request: AttackRequest) -> ModelBundle:
        config = get_model_variant_config(
            model_name=request.model_name or "",
            dataset_name=request.dataset_name or "",
            catalog=self.catalog,
        )
        checkpoint_path, weight_source = config.resolve_checkpoint_path(request.checkpoint_path)
        self._validate_assets(config=config, checkpoint_path=checkpoint_path)
        model = self._load_model(config=config, checkpoint_path=checkpoint_path)
        resolved_input_size = tuple(request.input_size or config.input_size)

        return ModelBundle(
            model=model,
            metadata={
                "model_name": config.model_name,
                "dataset_name": config.dataset_name,
                "resolved_checkpoint_path": str(checkpoint_path),
                "resolved_weight_source": weight_source,
                "num_classes": config.num_classes,
                "input_size": resolved_input_size,
                "threshold": request.threshold,
            },
        )

    def get_model(self, *, request: AttackRequest):
        return self.get_model_bundle(request=request).model

    def _load_model(self, *, config: ModelVariantConfig, checkpoint_path: Path):
        if config.model_name == "mlgcn":
            if config.adj_path is None or config.word_vec_path is None:
                raise ModelConfigError(
                    "ML-GCN 的目录配置中必须提供 adj_path 和 word_vec_path。",
                    details={
                        "model_name": config.model_name,
                        "dataset_name": config.dataset_name,
                    },
                )
            return load_mlgcn_model(
                checkpoint_path=checkpoint_path,
                num_classes=config.num_classes,
                adj_path=config.adj_path,
                word_vec_path=config.word_vec_path,
                t=config.graph_threshold,
            )

        return load_mlliw_model(
            checkpoint_path=checkpoint_path,
            num_classes=config.num_classes,
        )

    def _validate_assets(self, *, config: ModelVariantConfig, checkpoint_path: Path) -> None:
        _ensure_asset_exists(checkpoint_path, asset_label="checkpoint", config=config)
        if config.model_name != "mlgcn":
            return
        if config.adj_path is None or config.word_vec_path is None:
            raise ModelConfigError(
                "ML-GCN 必须同时提供 adj_path 和 word_vec_path。",
                details={
                    "model_name": config.model_name,
                    "dataset_name": config.dataset_name,
                },
            )
        _ensure_asset_exists(config.adj_path, asset_label="adjacency", config=config)
        _ensure_asset_exists(config.word_vec_path, asset_label="word_vectors", config=config)
