"""Base class and registry for defense implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from adv_lib.engine.reporter import BaseReporter


class BaseDefense(ABC):
    """Abstract base class for all defense training implementations."""

    name = "base"
    parameter_schema: dict[str, Any] = {}

    @abstractmethod
    def run(
        self,
        *,
        request: Any,
        model_provider: Any,
        dataset_provider: Any,
        reporter: BaseReporter,
        cancel_event: Any,
    ) -> dict[str, Any]:
        """Run defense training and return a structured result dict."""
