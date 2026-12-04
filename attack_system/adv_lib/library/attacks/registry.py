"""Registry utilities for attack implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from adv_lib.core.constants import TARGETED, UNTARGETED
from adv_lib.core.exceptions import RegistryError

if False:  # pragma: no cover
    from adv_lib.library.attacks.base import BaseAttack

AttackType = TypeVar("AttackType", bound="BaseAttack")
ATTACK_REGISTRY: dict[str, type["BaseAttack"]] = {}

ATTACK_LABELS = {
    "fgsm": "ML-FGSM",
    "ifgsm": "ML-BIM",
    "mifgsm": "ML-MIM",
    "pgd": "ML-PGD",
    "ml_cw": "ML-CW",
    "ml_deepfool": "ML-DeepFool",
    "ml_jsma": "ML-JSMA",
    "ml_rank1": "ML-Rank1",
    "ml_rank2": "ML-Rank2",
    "boundary_attack": "ML-BA",
    "geoda": "ML-GeoDA",
    "hsja": "ML-HSJA",
    "mlae_sba": "ML-SBA",
    "mlae_sq": "ML-SA",
    "mlae_zoo": "ML-ZOO",
    "qeba": "ML-QEBA",
    "surfree": "ML-SurFree",
    "mla_lp": "MLA-LP",
}

ATTACK_PROBLEM_TYPES = {
    "ml_rank1": "ranking",
    "ml_rank2": "ranking",
}

IMPLEMENTED_TARGET_STRATEGIES = [
    "hide_single",
    "hide_all",
    "random_flip",
    "extreme_flip",
    "label_reduction",
    "label_augmentation",
    "show_all",
]


def register_attack(name: str | None = None) -> Callable[[type[AttackType]], type[AttackType]]:
    """Register an attack class under a stable lookup name."""

    def decorator(cls: type[AttackType]) -> type[AttackType]:
        attack_name = (name or getattr(cls, "name", None) or cls.__name__).lower()
        if attack_name in ATTACK_REGISTRY:
            raise RegistryError(f"攻击算法 '{attack_name}' 已经注册过了。")
        ATTACK_REGISTRY[attack_name] = cls
        return cls

    return decorator


def get_attack_class(name: str) -> type["BaseAttack"]:
    """Return the registered attack class for ``name``."""

    key = name.lower()
    if key not in ATTACK_REGISTRY:
        raise RegistryError(
            f"未知的攻击算法 '{name}'。当前可用算法：{sorted(ATTACK_REGISTRY.keys())}。"
        )
    return ATTACK_REGISTRY[key]


def create_attack(name: str) -> "BaseAttack":
    """Instantiate an attack by name."""

    return get_attack_class(name)()


def list_attacks() -> list[str]:
    """List registered attack names in sorted order."""

    return sorted(ATTACK_REGISTRY.keys())


def get_attacks_metadata() -> list[dict[str, Any]]:
    """Return structured metadata for all registered attacks."""

    base_gradient_schema = {
        "epsilon": {"type": "float", "default": 0.1, "min": 0},
        "step_size": {"type": "float", "default": 0.01, "min": 0},
        "max_iters": {"type": "int", "default": 10, "min": 1},
        "momentum": {"type": "float", "default": 1.0, "min": 0},
    }

    metadata_list: list[dict[str, Any]] = []
    for name, cls in ATTACK_REGISTRY.items():
        schema = getattr(cls, "parameter_schema", None) or {}
        if not schema and getattr(cls, "category", "") == "gradient":
            schema = dict(base_gradient_schema)
            if name == "fgsm":
                schema.pop("step_size", None)
                schema.pop("max_iters", None)
                schema.pop("momentum", None)
            elif name == "ifgsm":
                schema.pop("momentum", None)
            elif name == "pgd":
                schema.pop("momentum", None)

        metadata_list.append(
            {
                "value": name,
                "label": ATTACK_LABELS.get(name, str(getattr(cls, "name", name)).replace("_", "-").upper()),
                "category": getattr(cls, "category", "unknown"),
                "attack_setting": getattr(cls, "attack_setting", "unknown"),
                "progress_mode": getattr(cls, "progress_mode", "steps"),
                "problem_type": ATTACK_PROBLEM_TYPES.get(name, "classification"),
                "supported_norms": list(getattr(cls, "supported_norms", [])),
                "supported_attack_modes": list(getattr(cls, "supported_attack_modes", [])),
                "supported_target_strategies": _resolve_supported_target_strategies(cls),
                "target_strategy_dataset_limits": dict(
                    getattr(cls, "target_strategy_dataset_limits", {}) or {}
                ),
                "schema": schema,
            }
        )

    metadata_list.sort(key=lambda item: (item["attack_setting"], item["category"], item["value"]))
    return metadata_list


def _resolve_supported_target_strategies(cls: type["BaseAttack"]) -> list[str]:
    """Return implemented target-strategy values supported by an attack."""

    explicit = getattr(cls, "supported_target_strategies", None)
    if explicit is not None:
        return list(explicit)
    supported_modes = set(getattr(cls, "supported_attack_modes", []))
    strategies: list[str] = []
    if UNTARGETED in supported_modes:
        strategies.append(UNTARGETED)
    if TARGETED in supported_modes:
        strategies.extend(IMPLEMENTED_TARGET_STRATEGIES)
    return strategies
