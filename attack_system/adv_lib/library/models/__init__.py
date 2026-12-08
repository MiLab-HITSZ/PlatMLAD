"""Model catalog and lightweight inference adapters for stage two."""

from adv_lib.library.models.catalog_provider import CatalogModelProvider
from adv_lib.library.models.config import ModelVariantConfig
from adv_lib.library.models.mlgcn_adapter import GCNResnet, GraphConvolution, Model, build_mlgcn_backbone
from adv_lib.library.models.mlliw_adapter import Inceptionv3Rank, MultiLabelInceptionV3
from adv_lib.library.models.smoke_assets import ensure_smoke_assets

__all__ = [
    "CatalogModelProvider",
    "GCNResnet",
    "GraphConvolution",
    "Model",
    "ModelVariantConfig",
    "Inceptionv3Rank",
    "MultiLabelInceptionV3",
    "build_mlgcn_backbone",
    "ensure_smoke_assets",
]
