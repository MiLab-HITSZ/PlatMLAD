"""Dummy dataset provider for tests and quick-start examples."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from adv_lib.core.constants import TARGETED
from adv_lib.library.providers.base_dataset_provider import BaseDatasetProvider
from adv_lib.library.providers.registry import register_dataset_provider
from adv_lib.schemas.attack_request import AttackRequest


@register_dataset_provider("dummy")
class DummyDatasetProvider(BaseDatasetProvider):
    """Generates deterministic image-like tensors and multi-hot labels."""

    def __init__(
        self,
        *,
        batch_size: int = 4,
        input_shape: tuple[int, int, int] = (1, 4, 4),
        num_classes: int = 3,
        seed: int = 11,
    ) -> None:
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.seed = seed

    def get_dataloader(
        self,
        *,
        dataset_name: str,
        batch_size: int,
        request: AttackRequest | None = None,
    ) -> DataLoader:
        sample_count = int((request.extra_params.get("sample_count") if request is not None else None) or batch_size)
        sample_count = max(sample_count, 1)
        generator = torch.Generator().manual_seed(self.seed)
        inputs = torch.rand((sample_count, *self.input_shape), generator=generator)
        labels = (torch.rand((sample_count, self.num_classes), generator=generator) > 0.5).float()
        if request is not None:
            request.extra_params["_resolved_sample_count"] = sample_count
            request.extra_params["_resolved_dataset_size"] = sample_count
        dataset = list(zip(inputs, labels))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: {
                "inputs": torch.stack([item[0] for item in batch], dim=0),
                "labels": torch.stack([item[1] for item in batch], dim=0),
            },
        )

    def get_batch(self, *, request: AttackRequest) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed)
        inputs = torch.rand((self.batch_size, *self.input_shape), generator=generator)
        labels = (torch.rand((self.batch_size, self.num_classes), generator=generator) > 0.5).float()
        batch: dict[str, torch.Tensor] = {"inputs": inputs, "labels": labels}

        if request.attack_mode == TARGETED:
            target_labels = 1.0 - labels
            batch["target_labels"] = target_labels
        return batch
