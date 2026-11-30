"""Synchronous execution engine for defense training runs."""

from __future__ import annotations

from typing import Any

from adv_lib.engine.reporter import BaseReporter, MemoryReporter
from adv_lib.library.defenses.registry import create_defense
from adv_lib.library.providers.base_dataset_provider import BaseDatasetProvider
from adv_lib.library.providers.base_model_provider import BaseModelProvider


class DefenseEngine:
    """Core orchestrator for defense training tasks."""

    def __init__(
        self,
        *,
        model_provider: BaseModelProvider,
        dataset_provider: BaseDatasetProvider,
        reporter: BaseReporter | None = None,
    ) -> None:
        self.model_provider = model_provider
        self.dataset_provider = dataset_provider
        self.reporter = reporter or MemoryReporter()

    def run(self, request: Any, cancel_event: Any) -> dict[str, Any]:
        """Run one defense request synchronously and return a structured result."""

        self.reporter.reset()
        self.reporter.log(f"开始执行防御训练：{request.defense_name}。")

        defense = create_defense(request.defense_name)

        result = defense.run(
            request=request,
            model_provider=self.model_provider,
            dataset_provider=self.dataset_provider,
            reporter=self.reporter,
            cancel_event=cancel_event,
        )

        result["logs"] = list(self.reporter.logs)
        result["metrics"] = dict(self.reporter.metrics)
        return result
