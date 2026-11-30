"""Deterministic dummy model provider used for examples and tests."""

from __future__ import annotations

import torch

from adv_lib.library.providers.base_model_provider import BaseModelProvider
from adv_lib.library.providers.registry import register_model_provider
from adv_lib.schemas.attack_request import AttackRequest


class DummyMultiLabelModel(torch.nn.Module):
    """A tiny linear model that outputs logits for multi-label tests."""

    def __init__(self, input_shape: tuple[int, int, int], num_classes: int) -> None:
        super().__init__()
        channels, height, width = input_shape
        self.flatten = torch.nn.Flatten()
        self.classifier = torch.nn.Linear(channels * height * width, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.flatten(inputs))


@register_model_provider("dummy")
class DummyModelProvider(BaseModelProvider):
    """Returns a reproducible tiny model for local experimentation."""

    def __init__(
        self,
        *,
        input_shape: tuple[int, int, int] = (1, 4, 4),
        num_classes: int = 3,
        seed: int = 7,
    ) -> None:
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.seed = seed

    def get_model(self, *, request: AttackRequest) -> torch.nn.Module:
        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            model = DummyMultiLabelModel(self.input_shape, self.num_classes)
        return model