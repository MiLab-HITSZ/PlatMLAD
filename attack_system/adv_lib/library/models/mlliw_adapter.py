"""ML-LIW adapter implemented to match the reference project structure."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn import Parameter
from torchvision import models as torchvision_models

from adv_lib.core.exceptions import ModelLoadError


def _normalize_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            maybe_state_dict = checkpoint.get(key)
            if isinstance(maybe_state_dict, Mapping):
                checkpoint = maybe_state_dict
                break

    if not isinstance(checkpoint, Mapping):
        raise ModelLoadError("ML-LIW checkpoint 中未找到 state dict。")

    state_dict: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        normalized_key = key[7:] if key.startswith("module.") else key
        state_dict[normalized_key] = value
    if not state_dict:
        raise ModelLoadError("ML-LIW checkpoint 中未找到张量参数。")
    return state_dict


class Inceptionv3Rank(nn.Module):
    """Reference-project ML-LIW classifier wrapper that returns logits."""

    def __init__(self, model: nn.Module, num_classes: int) -> None:
        super().__init__()
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes, bias=True)
        self.model = model
        self.num_classes = num_classes
        self.std = Parameter(torch.tensor([0.5, 0.5, 0.5]))
        self.mean = Parameter(torch.tensor([0.5, 0.5, 0.5]))
        self.std.requires_grad = False
        self.mean.requires_grad = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.permute(0, 2, 3, 1) - self.mean
        x = x / self.std
        x = x.permute(0, 3, 1, 2)
        x = self.model(x)
        if hasattr(x, "logits"):
            return x.logits
        if isinstance(x, tuple):
            return x[0]
        return x


class MultiLabelInceptionV3(Inceptionv3Rank):
    """Backward-compatible export that now matches the original structure."""

    def __init__(self, *, num_classes: int) -> None:
        super().__init__(torchvision_models.inception_v3(weights=None, init_weights=True), num_classes)


def load_mlliw_model(*, checkpoint_path: Path, num_classes: int) -> Inceptionv3Rank:
    """Build an ML-LIW model using the original project structure."""

    model = MultiLabelInceptionV3(num_classes=num_classes)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    except OSError as error:
        raise ModelLoadError(f"加载 ML-LIW checkpoint 失败：'{checkpoint_path}'。") from error
    except RuntimeError as error:
        raise ModelLoadError(f"反序列化 ML-LIW checkpoint 失败：'{checkpoint_path}'。") from error

    state_dict = _normalize_state_dict(checkpoint)
    try:
        model.load_state_dict(state_dict, strict=False)
    except RuntimeError as error:
        raise ModelLoadError(
            f"ML-LIW checkpoint '{checkpoint_path}' 与期望的原始网络结构不匹配。"
        ) from error

    return model
