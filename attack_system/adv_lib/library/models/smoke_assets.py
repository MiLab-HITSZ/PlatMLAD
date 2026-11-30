"""Helpers that bootstrap tiny built-in assets for local smoke runs."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from adv_lib.library.models.config import DEFAULT_MODEL_ASSET_ROOT
from adv_lib.library.models.mlgcn_adapter import build_mlgcn_backbone, load_mlgcn_model
from adv_lib.library.models.mlliw_adapter import MultiLabelInceptionV3, load_mlliw_model

_SMOKE_DATASET_NAME = "voc2007"
_SMOKE_NUM_CLASSES = 20


def _write_pickle(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def _ensure_mlgcn_assets(asset_root: Path) -> None:
    model_root = asset_root / "mlgcn" / _SMOKE_DATASET_NAME
    checkpoint_path = model_root / "model_best.pth.tar"
    adj_path = model_root / "adj.pkl"
    word_vec_path = model_root / "glove_word2vec.pkl"
    if checkpoint_path.exists() and adj_path.exists() and word_vec_path.exists():
        try:
            load_mlgcn_model(
                checkpoint_path=checkpoint_path,
                num_classes=_SMOKE_NUM_CLASSES,
                adj_path=adj_path,
                word_vec_path=word_vec_path,
            )
            return
        except Exception:
            pass

    generator = torch.Generator().manual_seed(7)
    adjacency = torch.eye(_SMOKE_NUM_CLASSES, dtype=torch.float32)
    counts = torch.ones(_SMOKE_NUM_CLASSES, dtype=torch.float32)
    word_vectors = torch.rand((_SMOKE_NUM_CLASSES, 300), generator=generator, dtype=torch.float32)

    _write_pickle(adj_path, {"adj": adjacency.numpy(), "nums": counts.numpy()})
    _write_pickle(word_vec_path, np.asarray(word_vectors.numpy(), dtype=np.float32))

    model = build_mlgcn_backbone(
        num_classes=_SMOKE_NUM_CLASSES,
        adj_path=adj_path,
    )
    torch.save({"state_dict": model.state_dict()}, checkpoint_path)


def _ensure_mlliw_assets(asset_root: Path) -> None:
    model_root = asset_root / "mlliw" / _SMOKE_DATASET_NAME
    checkpoint_path = model_root / "model_best.pth.tar"
    if checkpoint_path.exists():
        try:
            load_mlliw_model(
                checkpoint_path=checkpoint_path,
                num_classes=_SMOKE_NUM_CLASSES,
            )
            return
        except Exception:
            pass

    torch.manual_seed(17)
    model = MultiLabelInceptionV3(num_classes=_SMOKE_NUM_CLASSES)
    with torch.no_grad():
        model.model.fc.bias.copy_(torch.linspace(-2.0, 2.0, steps=_SMOKE_NUM_CLASSES))

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)


def ensure_smoke_assets(asset_root: Path | str | None = None) -> Path:
    """Create tiny built-in assets used by the stage-two smoke examples."""

    resolved_root = Path(asset_root).expanduser().resolve() if asset_root else DEFAULT_MODEL_ASSET_ROOT
    _ensure_mlgcn_assets(resolved_root)
    _ensure_mlliw_assets(resolved_root)
    return resolved_root
