"""Public package exports for the multi-label adversarial attack library."""

from __future__ import annotations

__all__ = [
    "AttackEngine",
    "AttackRequest",
    "AttackResult",
    "BaseReporter",
    "ConsoleReporter",
    "MemoryReporter",
    "BaseSuccessEvaluator",
    "ThresholdSuccessEvaluator",
    "CatalogModelProvider",
    "CatalogDatasetProvider",
    "map_exception",
]


def __getattr__(name: str):
    if name == "AttackEngine":
        from adv_lib.engine.attack_engine_v2 import AttackEngine

        return AttackEngine
    if name == "AttackRequest":
        from adv_lib.schemas.attack_request import AttackRequest

        return AttackRequest
    if name == "AttackResult":
        from adv_lib.schemas.attack_result import AttackResult

        return AttackResult
    if name in {"BaseReporter", "ConsoleReporter", "MemoryReporter"}:
        from adv_lib.engine.reporter import BaseReporter, ConsoleReporter, MemoryReporter

        return {
            "BaseReporter": BaseReporter,
            "ConsoleReporter": ConsoleReporter,
            "MemoryReporter": MemoryReporter,
        }[name]
    if name in {"BaseSuccessEvaluator", "ThresholdSuccessEvaluator"}:
        from adv_lib.engine.evaluator import BaseSuccessEvaluator, ThresholdSuccessEvaluator

        return {
            "BaseSuccessEvaluator": BaseSuccessEvaluator,
            "ThresholdSuccessEvaluator": ThresholdSuccessEvaluator,
        }[name]
    if name == "CatalogModelProvider":
        from adv_lib.library.models.catalog_provider import CatalogModelProvider

        return CatalogModelProvider
    if name == "CatalogDatasetProvider":
        from adv_lib.library.datasets.catalog_provider import CatalogDatasetProvider

        return CatalogDatasetProvider
    if name == "map_exception":
        from adv_lib.core.error_handler import map_exception

        return map_exception
    raise AttributeError(f"模块 'adv_lib' 不存在属性 {name!r}。")
