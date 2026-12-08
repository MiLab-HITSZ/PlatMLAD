"""Registry utilities for defense implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from adv_lib.core.exceptions import RegistryError

if False:  # pragma: no cover
    from adv_lib.library.defenses.base import BaseDefense

DefenseType = TypeVar("DefenseType", bound="BaseDefense")
DEFENSE_REGISTRY: dict[str, type["BaseDefense"]] = {}

DEFENSE_LABELS: dict[str, str] = {
    "ml_adp": "ML-ADP",
    "ml_gal": "ML-GAL",
    "ml_gpmr": "ML-GPMR",
    "ml_ncen": "ML-NCEn",
}


def register_defense(
    name: str | None = None,
) -> Callable[[type[DefenseType]], type[DefenseType]]:
    """Register a defense class under a stable lookup name."""

    def decorator(cls: type[DefenseType]) -> type[DefenseType]:
        defense_name = (name or getattr(cls, "name", None) or cls.__name__).lower()
        if defense_name in DEFENSE_REGISTRY:
            raise RegistryError(f"防御方法 '{defense_name}' 已经注册过了。")
        DEFENSE_REGISTRY[defense_name] = cls
        return cls

    return decorator


def get_defense_class(name: str) -> type["BaseDefense"]:
    """Return the registered defense class for ``name``."""

    key = name.lower()
    if key not in DEFENSE_REGISTRY:
        raise RegistryError(
            f"未知的防御方法 '{name}'。当前可用方法：{sorted(DEFENSE_REGISTRY.keys())}。"
        )
    return DEFENSE_REGISTRY[key]


def create_defense(name: str) -> "BaseDefense":
    """Instantiate a defense by name."""

    return get_defense_class(name)()


def list_defenses() -> list[str]:
    """List registered defense names in sorted order."""

    return sorted(DEFENSE_REGISTRY.keys())


def get_defenses_metadata() -> list[dict[str, Any]]:
    """Return structured metadata for all registered defenses."""

    metadata_list: list[dict[str, Any]] = []
    for name, cls in DEFENSE_REGISTRY.items():
        metadata_list.append(
            {
                "value": name,
                "label": DEFENSE_LABELS.get(
                    name, str(getattr(cls, "name", name)).replace("_", "-").upper()
                ),
                "schema": dict(getattr(cls, "parameter_schema", {})),
            }
        )
    metadata_list.sort(key=lambda item: item["value"])
    return metadata_list
