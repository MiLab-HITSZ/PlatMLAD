"""Abstract dataset-provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from adv_lib.schemas.attack_request import AttackRequest


class BaseDatasetProvider(ABC):
    """Abstraction layer for obtaining a single attack batch."""

    def get_dataloader(
        self,
        *,
        dataset_name: str,
        batch_size: int,
        request: AttackRequest | None = None,
    ) -> Any:
        """Optionally return a DataLoader for the requested dataset."""

        raise NotImplementedError(
            f"{type(self).__name__} 尚未实现 get_dataloader()。"
        )

    @abstractmethod
    def get_batch(self, *, request: AttackRequest) -> dict[str, Any]:
        """Return one batch containing at least inputs and labels."""
