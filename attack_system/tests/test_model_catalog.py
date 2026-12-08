import json
import pickle
import importlib
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

from adv_lib import AttackEngine, AttackRequest
from adv_lib.core.error_handler import map_exception
from adv_lib.core.exceptions import (
    ModelAssetNotFoundError,
    ModelConfigError,
    UnsupportedModelError,
    ValidationError,
)
from adv_lib.library.models import catalog_provider as catalog_provider_module
from adv_lib.library.models import config as model_config_module
from adv_lib.library.models.catalog_provider import CatalogModelProvider
from adv_lib.library.models.mlgcn_adapter import build_mlgcn_backbone
from adv_lib.library.models.mlliw_adapter import MultiLabelInceptionV3
from adv_lib.library.providers.dummy_dataset_provider import DummyDatasetProvider


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_pickle(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def _build_mlgcn_assets(root: Path, *, dataset_name: str = "voc2007", num_classes: int = 20) -> Path:
    model_root = root / "mlgcn" / dataset_name
    model_root.mkdir(parents=True, exist_ok=True)

    adjacency = torch.eye(num_classes, dtype=torch.float32)
    counts = torch.ones(num_classes, dtype=torch.float32)
    word_vectors = torch.linspace(
        0.0,
        1.0,
        steps=num_classes * 300,
        dtype=torch.float32,
    ).reshape(num_classes, 300)

    _write_pickle(model_root / "adj.pkl", {"adj": adjacency.numpy(), "nums": counts.numpy()})
    _write_pickle(model_root / "glove_word2vec.pkl", word_vectors.numpy())

    model = build_mlgcn_backbone(
        num_classes=num_classes,
        adj_path=model_root / "adj.pkl",
    )
    torch.save({"state_dict": model.state_dict()}, model_root / "model_best.pth.tar")
    return model_root


def _build_mlliw_assets(root: Path, *, dataset_name: str = "voc2007", num_classes: int = 20) -> Path:
    model_root = root / "mlliw" / dataset_name
    model_root.mkdir(parents=True, exist_ok=True)

    model = MultiLabelInceptionV3(num_classes=num_classes)
    with torch.no_grad():
        model.model.fc.bias.copy_(torch.linspace(-2.0, 2.0, steps=num_classes))
    torch.save(model.state_dict(), model_root / "model_best.pth.tar")
    return model_root


def test_default_model_asset_roots_are_project_local(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.delenv("ATTACK_SYSTEM_MODEL_ROOT", raising=False)
        scoped_monkeypatch.delenv("ATTACK_SYSTEM_MODEL_DATA_ROOT", raising=False)

        reloaded_config = importlib.reload(model_config_module)

        assert reloaded_config.DEFAULT_MODEL_ASSET_ROOT == PROJECT_ROOT / "model_assets"
        assert reloaded_config.DEFAULT_MODEL_DATA_ROOT == PROJECT_ROOT / "dataset_assets"
    importlib.reload(model_config_module)


def test_model_asset_roots_respect_environment_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_root = tmp_path / "server_checkpoints"
    data_root = tmp_path / "server_data"
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.setenv("ATTACK_SYSTEM_MODEL_ROOT", str(checkpoint_root))
        scoped_monkeypatch.setenv("ATTACK_SYSTEM_MODEL_DATA_ROOT", str(data_root))

        reloaded_config = importlib.reload(model_config_module)

        assert reloaded_config.DEFAULT_MODEL_ASSET_ROOT == checkpoint_root
        assert reloaded_config.DEFAULT_MODEL_DATA_ROOT == data_root
    importlib.reload(model_config_module)


def test_model_catalog_uses_resource_catalog_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_root = tmp_path / "server_checkpoints"
    data_root = tmp_path / "server_model_data"
    monkeypatch.setenv("SERVER_CHECKPOINT_ROOT", str(checkpoint_root))
    monkeypatch.setenv("SERVER_MODEL_DATA_ROOT", str(data_root))
    catalog_path = tmp_path / "resource_catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "models": {
                    "mlgcn": {
                        "voc2007": {
                            "num_classes": 20,
                            "checkpoint": "${SERVER_CHECKPOINT_ROOT}/custom/mlgcn-voc2007.pth.tar",
                            "adj": "${SERVER_MODEL_DATA_ROOT}/graphs/voc2007-adj.pkl",
                            "word_vec": "${SERVER_MODEL_DATA_ROOT}/vectors/voc2007-glove.pkl",
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ATTACK_SYSTEM_RESOURCE_CATALOG", str(catalog_path))

    catalog = model_config_module.build_default_catalog()
    config = catalog[("mlgcn", "voc2007")]

    assert config.builtin_checkpoint_path == checkpoint_root / "custom" / "mlgcn-voc2007.pth.tar"
    assert config.adj_path == data_root / "graphs" / "voc2007-adj.pkl"
    assert config.word_vec_path == data_root / "vectors" / "voc2007-glove.pkl"


def test_attack_request_requires_model_name() -> None:
    request = AttackRequest(attack_name="fgsm", dataset_name="voc2007")

    with pytest.raises(ValidationError):
        request.validate()


def test_attack_request_requires_dataset_name() -> None:
    request = AttackRequest(attack_name="fgsm", model_name="mlgcn")

    with pytest.raises(ValidationError):
        request.validate()


def test_catalog_provider_rejects_unsupported_model(tmp_path: Path) -> None:
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="unknown",
        dataset_name="voc2007",
    )

    with pytest.raises(UnsupportedModelError):
        provider.get_model_bundle(request=request)


def test_catalog_provider_rejects_unsupported_dataset(tmp_path: Path) -> None:
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlgcn",
        dataset_name="unknown",
    )

    with pytest.raises(ModelConfigError):
        provider.get_model_bundle(request=request)


def test_checkpoint_path_missing_raises_asset_error(tmp_path: Path) -> None:
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlliw",
        dataset_name="voc2007",
        checkpoint_path=str(tmp_path / "does-not-exist.pth.tar"),
    )

    with pytest.raises(ModelAssetNotFoundError):
        provider.get_model_bundle(request=request)


def test_default_provider_keeps_mlgcn_data_assets_under_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_root = tmp_path / "checkpoint"
    data_root = tmp_path / "data"
    monkeypatch.setattr(catalog_provider_module, "DEFAULT_MODEL_ASSET_ROOT", checkpoint_root)
    monkeypatch.setattr(model_config_module, "DEFAULT_MODEL_ASSET_ROOT", checkpoint_root)
    monkeypatch.setattr(model_config_module, "DEFAULT_MODEL_DATA_ROOT", data_root)

    provider = CatalogModelProvider()
    config = provider.catalog[("mlgcn", "voc2012")]

    assert config.builtin_checkpoint_path == checkpoint_root.resolve() / "mlgcn" / "voc2012" / "model_best.pth.tar"
    assert config.adj_path == data_root.resolve() / "voc2012" / "voc2012_adj.pkl"
    assert config.word_vec_path == data_root.resolve() / "voc2012" / "glove_word2vec.pkl"


def test_builtin_checkpoint_fallback_records_metadata(tmp_path: Path) -> None:
    _build_mlgcn_assets(tmp_path)
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlgcn",
        dataset_name="voc2007",
    )

    bundle = provider.get_model_bundle(request=request)

    assert bundle.metadata["resolved_weight_source"] == "builtin"
    assert bundle.metadata["resolved_checkpoint_path"].endswith("model_best.pth.tar")
    assert bundle.metadata["num_classes"] == 20


def test_mlgcn_requires_adj_and_word_vector_assets(tmp_path: Path) -> None:
    model_root = tmp_path / "mlgcn" / "voc2007"
    model_root.mkdir(parents=True, exist_ok=True)
    build_root = tmp_path / "_build_assets"
    build_root.mkdir(parents=True, exist_ok=True)
    adjacency = torch.eye(20, dtype=torch.float32)
    counts = torch.ones(20, dtype=torch.float32)
    word_vectors = torch.randn(20, 300)
    _write_pickle(build_root / "adj.pkl", {"adj": adjacency.numpy(), "nums": counts.numpy()})
    _write_pickle(build_root / "glove_word2vec.pkl", word_vectors.numpy())
    model = build_mlgcn_backbone(
        num_classes=20,
        adj_path=build_root / "adj.pkl",
    )
    torch.save({"state_dict": model.state_dict()}, model_root / "model_best.pth.tar")

    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlgcn",
        dataset_name="voc2007",
    )

    with pytest.raises(ModelAssetNotFoundError):
        provider.get_model_bundle(request=request)


def test_mlgcn_loads_checkpoint_state_dict_format(tmp_path: Path) -> None:
    _build_mlgcn_assets(tmp_path)
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlgcn",
        dataset_name="voc2007",
    )

    model = provider.get_model(request=request)
    model.eval()
    with torch.no_grad():
        logits = model(torch.rand(1, 3, 448, 448))

    assert logits.shape == (1, 20)


def test_mlgcn_backbone_exposes_optimizer_param_groups(tmp_path: Path) -> None:
    model_root = _build_mlgcn_assets(tmp_path)
    model = build_mlgcn_backbone(
        num_classes=20,
        adj_path=model_root / "adj.pkl",
    )

    param_groups = model.get_config_optim(lr=0.01, lrp=0.1)

    assert [group["lr"] for group in param_groups] == [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.01, 0.01]
    grouped_param_ids = {id(param) for group in param_groups for param in group["params"]}
    assert id(model.features[0].weight) in grouped_param_ids
    assert id(model.features[4][0].conv1.weight) in grouped_param_ids
    assert id(model.gc1.weight) in grouped_param_ids
    assert id(model.gc2.weight) in grouped_param_ids


def test_mlliw_loads_current_checkpoint_format(tmp_path: Path) -> None:
    _build_mlliw_assets(tmp_path)
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlliw",
        dataset_name="voc2007",
    )

    model = provider.get_model(request=request)
    model.eval()
    with torch.no_grad():
        logits = model(torch.rand(1, 3, 448, 448))

    assert logits.shape == (1, 20)


@pytest.mark.parametrize("model_name", ["mlgcn", "mlliw"])
def test_model_outputs_are_logits_not_probabilities(tmp_path: Path, model_name: str) -> None:
    if model_name == "mlgcn":
        _build_mlgcn_assets(tmp_path)
    else:
        _build_mlliw_assets(tmp_path)

    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name=model_name,
        dataset_name="voc2007",
    )

    model = provider.get_model(request=request)
    model.eval()
    with torch.no_grad():
        logits = model(torch.rand(1, 3, 448, 448))

    assert logits.shape == (1, 20)
    assert logits.min().item() < 0.0 or logits.max().item() > 1.0


def test_user_checkpoint_takes_priority_over_builtin_weights(tmp_path: Path) -> None:
    _build_mlliw_assets(tmp_path)
    user_checkpoint = tmp_path / "custom-user-checkpoint.pth.tar"

    model = MultiLabelInceptionV3(num_classes=20)
    with torch.no_grad():
        model.model.fc.bias.fill_(3.0)
    torch.save({"state_dict": model.state_dict()}, user_checkpoint)

    engine = AttackEngine(
        model_provider=CatalogModelProvider(asset_root=tmp_path),
        dataset_provider=DummyDatasetProvider(
            input_shape=(3, 448, 448),
            num_classes=20,
            batch_size=1,
        ),
    )
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlliw",
        dataset_name="voc2007",
        checkpoint_path=str(user_checkpoint),
        input_size=(448, 448),
    )

    result = engine.run(request)

    assert result.metrics["resolved_weight_source"] == "user"
    assert result.metrics["resolved_checkpoint_path"] == str(user_checkpoint.resolve())
    assert result.adv_examples.shape == (1, 3, 448, 448)


def test_map_exception_returns_stable_error_payload(tmp_path: Path) -> None:
    provider = CatalogModelProvider(asset_root=tmp_path)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="mlgcn",
        dataset_name="unknown",
    )

    with pytest.raises(ModelConfigError) as error_info:
        provider.get_model_bundle(request=request)

    payload = map_exception(error_info.value)

    assert payload["error_type"] == "ModelConfigError"
    assert payload["error_code"] == "model_config_error"
    assert payload["details"]["model_name"] == "mlgcn"
