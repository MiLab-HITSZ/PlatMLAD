"""Abstract model-provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from adv_lib.core.types import ModelBundle
from adv_lib.schemas.attack_request import AttackRequest


class BaseModelProvider(ABC):
    """Abstraction layer for obtaining attack-ready models."""

    def get_model_bundle(self, *, request: AttackRequest) -> ModelBundle:
        """Return the resolved model alongside optional provider metadata."""

        return ModelBundle(model=self.get_model(request=request))

    @abstractmethod
    def get_model(self, *, request: AttackRequest) -> torch.nn.Module:
        """Return a model compatible with the current request."""
