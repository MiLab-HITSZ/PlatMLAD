"""ML-GCN adapter implemented to match the reference project structure."""

from __future__ import annotations

import math
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn import Parameter
from torchvision import models as torchvision_models

from adv_lib.core.exceptions import ModelConfigError, ModelLoadError

DEFAULT_GCN_THRESHOLD = 0.4
DEFAULT_WORD_VECTOR_DIM = 300


def _load_pickle_payload(path: Path) -> Any:
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except OSError as error:
        raise ModelLoadError(f"读取模型资源失败：'{path}'。") from error
    except pickle.PickleError as error:
        raise ModelLoadError(f"反序列化模型资源失败：'{path}'。") from error


def _normalize_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            maybe_state_dict = checkpoint.get(key)
            if isinstance(maybe_state_dict, Mapping):
                checkpoint = maybe_state_dict
                break

    if not isinstance(checkpoint, Mapping):
        raise ModelLoadError("ML-GCN checkpoint 中未找到 state dict。")

    state_dict: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        normalized_key = key[7:] if key.startswith("module.") else key
        state_dict[normalized_key] = value

    if not state_dict:
        raise ModelLoadError("ML-GCN checkpoint 中未找到张量参数。")
    return state_dict


def load_word_vectors(path: Path, *, num_classes: int) -> np.ndarray:
    """Load the ML-GCN word vectors with the original reference-project shape."""

    payload = _load_pickle_payload(path)
    if isinstance(payload, Mapping):
        for key in ("word_vec", "word_vectors", "vectors", "embeddings"):
            if key in payload:
                payload = payload[key]
                break

    word_vectors = np.asarray(payload, dtype=np.float32)
    if word_vectors.ndim != 2:
        raise ModelConfigError("word vectors 必须是二维张量风格数组。")
    if word_vectors.shape[0] != num_classes:
        raise ModelConfigError(
            "加载得到的 word vectors 与配置的 num_classes 不一致。",
            details={
                "expected_rows": num_classes,
                "actual_shape": tuple(word_vectors.shape),
                "path": str(path),
            },
        )
    if word_vectors.shape[1] != DEFAULT_WORD_VECTOR_DIM:
        raise ModelConfigError(
            "ML-GCN 的 word vectors 必须使用原始的 300 维表示。",
            details={
                "expected_dim": DEFAULT_WORD_VECTOR_DIM,
                "actual_shape": tuple(word_vectors.shape),
                "path": str(path),
            },
        )
    return word_vectors


def gen_A(*, num_classes: int, threshold: float, adj_file: Path) -> np.ndarray:
    """Generate the adjacency matrix exactly as in the reference project."""

    payload = _load_pickle_payload(adj_file)
    if isinstance(payload, Mapping) and "adj" in payload and "nums" in payload:
        adjacency = np.asarray(payload["adj"], dtype=np.float32)
        nums = np.asarray(payload["nums"], dtype=np.float32)
        if adjacency.shape != (num_classes, num_classes):
            raise ModelConfigError(
                "加载得到的邻接矩阵形状与配置的 num_classes 不一致。",
                details={
                    "expected_shape": (num_classes, num_classes),
                    "actual_shape": tuple(adjacency.shape),
                    "path": str(adj_file),
                },
            )
        if nums.shape[0] != num_classes:
            raise ModelConfigError(
                "加载得到的邻接计数与配置的 num_classes 不一致。",
                details={
                    "expected_rows": num_classes,
                    "actual_shape": tuple(nums.shape),
                    "path": str(adj_file),
                },
            )
        nums = nums[:, np.newaxis]
        adjacency = adjacency / nums
        adjacency[adjacency < threshold] = 0
        adjacency[adjacency >= threshold] = 1
        adjacency = adjacency * 0.25 / (adjacency.sum(0, keepdims=True) + 1e-6)
        adjacency = adjacency + np.identity(num_classes, dtype=np.float32)
        return adjacency.astype(np.float32)

    adjacency = np.asarray(payload, dtype=np.float32)
    if adjacency.ndim != 2 or adjacency.shape != (num_classes, num_classes):
        raise ModelConfigError(
            "adjacency 必须是原始 {'adj', 'nums'} 结构，或处理后的方阵。",
            details={
                "expected_shape": (num_classes, num_classes),
                "actual_shape": tuple(adjacency.shape) if adjacency.ndim > 0 else (),
                "path": str(adj_file),
            },
        )
    return adjacency


def gen_adj(adjacency: torch.Tensor) -> torch.Tensor:
    """Normalize the adjacency matrix exactly as in the reference project."""

    degree = torch.pow(adjacency.sum(1).float(), -0.5)
    degree = torch.diag(degree)
    return torch.matmul(torch.matmul(adjacency, degree).t(), degree)


class GraphConvolution(nn.Module):
    """Simple GCN layer matching the reference implementation."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.Tensor(1, 1, out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, inputs: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(inputs, self.weight)
        output = torch.matmul(adjacency, support)
        if self.bias is not None:
            return output + self.bias
        return output


class GCNResnet(nn.Module):
    """Reference-project ML-GCN backbone that outputs raw logits."""

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        in_channel: int = DEFAULT_WORD_VECTOR_DIM,
        t: float = 0.0,
        adj_file: Path | None = None,
    ) -> None:
        super().__init__()
        if adj_file is None:
            raise ModelConfigError("ML-GCN 构建图结构时必须提供 adj_file。")

        self.features = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
        self.num_classes = num_classes
        self.pooling = nn.MaxPool2d(14, 14)

        self.gc1 = GraphConvolution(in_channel, 1024)
        self.gc2 = GraphConvolution(1024, 2048)
        self.relu = nn.LeakyReLU(0.2)

        generated_adjacency = gen_A(num_classes=num_classes, threshold=t, adj_file=adj_file)
        self.A = Parameter(torch.from_numpy(generated_adjacency).float())

        self.image_normalization_mean = [0.485, 0.456, 0.406]
        self.image_normalization_std = [0.229, 0.224, 0.225]

    def get_config_optim(self, lr: float, lrp: float) -> list[dict[str, Any]]:
        """Return ML-GCN optimizer groups used by the reference training code."""

        backbone_lr = lr * lrp
        return [
            {"params": list(self.features[0].parameters()), "lr": backbone_lr},
            {"params": list(self.features[1].parameters()), "lr": backbone_lr},
            {"params": list(self.features[4].parameters()), "lr": backbone_lr},
            {"params": list(self.features[5].parameters()), "lr": backbone_lr},
            {"params": list(self.features[6].parameters()), "lr": backbone_lr},
            {"params": list(self.features[7].parameters()), "lr": backbone_lr},
            {"params": list(self.gc1.parameters()), "lr": lr},
            {"params": list(self.gc2.parameters()), "lr": lr},
        ]

    def forward(self, feature: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        feature = self.features(feature)
        feature = self.pooling(feature)
        feature = feature.view(feature.size(0), -1)

        inp = inp[0]
        adjacency = gen_adj(self.A).detach()
        x = self.gc1(inp, adjacency)
        x = self.relu(x)
        x = self.gc2(x, adjacency)

        x = x.transpose(0, 1)
        x = torch.matmul(feature, x)
        return x


class Model(nn.Module):
    """Reference-project wrapper that injects fixed word vectors at inference time."""

    def __init__(self, model: GCNResnet, inp: np.ndarray) -> None:
        super().__init__()
        self.model = model
        inp = np.float32(inp)
        self.inp = Parameter(torch.from_numpy(np.expand_dims(inp, axis=0)), requires_grad=False)
        self.image_normalization_mean = [0.485, 0.456, 0.406]
        self.image_normalization_std = [0.229, 0.224, 0.225]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, self.inp)


def build_mlgcn_backbone(
    *,
    num_classes: int,
    adj_path: Path,
    t: float = DEFAULT_GCN_THRESHOLD,
    in_channel: int = DEFAULT_WORD_VECTOR_DIM,
    pretrained_imagenet: bool = False,
) -> GCNResnet:
    """Build the exact ML-GCN backbone.

    pretrained_imagenet=True 时使用 ImageNet 预训练 ResNet101 作为骨干
    （与原始 ML-GCN/NCEn 训练代码的 resnet101(pretrained=True) 一致），
    GCN 分类头仍为随机初始化；权重需已存在于本地 torch hub 缓存。
    """

    weights = "IMAGENET1K_V1" if pretrained_imagenet else None
    resnet101 = torchvision_models.resnet101(weights=weights)
    return GCNResnet(
        resnet101,
        num_classes,
        in_channel=in_channel,
        t=t,
        adj_file=adj_path,
    )


def load_mlgcn_model(
    *,
    checkpoint_path: Path,
    num_classes: int,
    adj_path: Path,
    word_vec_path: Path,
    t: float = DEFAULT_GCN_THRESHOLD,
) -> Model:
    """Build an ML-GCN model using the original project structure."""

    word_vectors = load_word_vectors(word_vec_path, num_classes=num_classes)
    base_model = build_mlgcn_backbone(
        num_classes=num_classes,
        adj_path=adj_path,
        t=t,
    )

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    except OSError as error:
        raise ModelLoadError(f"加载 ML-GCN checkpoint 失败：'{checkpoint_path}'。") from error
    except RuntimeError as error:
        raise ModelLoadError(f"反序列化 ML-GCN checkpoint 失败：'{checkpoint_path}'。") from error

    state_dict = _normalize_state_dict(checkpoint)
    wrapped_model = Model(base_model, word_vectors)

    try:
        if any(key.startswith("model.") or key == "inp" for key in state_dict):
            wrapped_model.load_state_dict(state_dict, strict=False)
            return wrapped_model

        base_model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise ModelLoadError(
            f"ML-GCN checkpoint '{checkpoint_path}' 与期望的原始网络结构不匹配。"
        ) from error

    return wrapped_model
