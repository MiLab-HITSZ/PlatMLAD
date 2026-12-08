"""Optional provider registries kept lightweight for future expansion."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from adv_lib.core.exceptions import RegistryError

ProviderType = TypeVar("ProviderType")
MODEL_PROVIDER_REGISTRY: dict[str, type[object]] = {}
DATASET_PROVIDER_REGISTRY: dict[str, type[object]] = {}


def _register(
    registry: dict[str, type[object]],
    kind: str,
    name: str | None,
) -> Callable[[type[ProviderType]], type[ProviderType]]:
    def decorator(cls: type[ProviderType]) -> type[ProviderType]:
        provider_name = (name or cls.__name__).lower()
        if provider_name in registry:
            kind_label = "模型" if kind == "Model" else "数据集"
            raise RegistryError(f"{kind_label} Provider '{provider_name}' 已经注册过了。")
        registry[provider_name] = cls
        return cls

    return decorator


def register_model_provider(name: str | None = None) -> Callable[[type[ProviderType]], type[ProviderType]]:
    return _register(MODEL_PROVIDER_REGISTRY, "Model", name)


def register_dataset_provider(name: str | None = None) -> Callable[[type[ProviderType]], type[ProviderType]]:
    return _register(DATASET_PROVIDER_REGISTRY, "Dataset", name)
