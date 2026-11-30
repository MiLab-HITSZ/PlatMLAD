from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")

torch = pytest.importorskip("torch")

from adv_lib import AttackRequest
from adv_lib.library.datasets import config as dataset_config_module
from adv_lib.library.datasets.catalog_provider import CatalogDatasetProvider
from adv_lib.library.datasets.voc_adapter import OBJECT_CATEGORIES


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_rgb_image(path: Path, *, size: tuple[int, int] = (24, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size=size, color=(128, 80, 32))
    image.save(path)


def _write_voc_csv(path: Path, image_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", *OBJECT_CATEGORIES])
        labels = [1 if index in {0, 3, 5} else -1 for index in range(len(OBJECT_CATEGORIES))]
        writer.writerow([image_name, *labels])


def _write_voc_csv_many(path: Path, image_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", *OBJECT_CATEGORIES])
        labels = [1 if index in {0, 3, 5} else -1 for index in range(len(OBJECT_CATEGORIES))]
        for image_name in image_names:
            writer.writerow([image_name, *labels])


def _build_minimal_voc(root: Path, dataset_name: str) -> None:
    dataset_root = root / dataset_name
    _make_rgb_image(dataset_root / "files" / "JPEGImages" / "000001.jpg")
    split = "test" if dataset_name == "voc2007" else "val"
    _write_voc_csv(dataset_root / f"classification_{split}.csv", "000001")


def _build_multi_voc(root: Path, dataset_name: str, image_names: list[str]) -> None:
    dataset_root = root / dataset_name
    for image_name in image_names:
        _make_rgb_image(dataset_root / "files" / "JPEGImages" / f"{image_name}.jpg")
    split = "test" if dataset_name == "voc2007" else "val"
    _write_voc_csv_many(dataset_root / f"classification_{split}.csv", image_names)


def _build_minimal_nuswide(root: Path) -> None:
    dataset_root = root / "nuswide"
    _make_rgb_image(dataset_root / "images" / "sample.jpg")
    csv_path = dataset_root / "nus_wide_data_val.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "tags"])
        writer.writerow(["images/sample.jpg", "['cat', 'dog']"])


def _build_minimal_coco(root: Path) -> None:
    dataset_root = root / "coco"
    _make_rgb_image(dataset_root / "val2014" / "0001.jpg")
    (dataset_root / "category.json").write_text(
        json.dumps({"cat": 0, "dog": 1, "bird": 2}),
        encoding="utf-8",
    )
    (dataset_root / "val_anno.json").write_text(
        json.dumps([{"file_name": "0001.jpg", "labels": [0, 2]}]),
        encoding="utf-8",
    )


def test_default_dataset_asset_root_is_project_local(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.delenv("ATTACK_SYSTEM_DATASET_ROOT", raising=False)

        reloaded_config = importlib.reload(dataset_config_module)

        assert reloaded_config.DEFAULT_DATASET_ASSET_ROOT == PROJECT_ROOT / "dataset_assets"
    importlib.reload(dataset_config_module)


def test_dataset_asset_root_respects_environment_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_root = tmp_path / "server_datasets"
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.setenv("ATTACK_SYSTEM_DATASET_ROOT", str(dataset_root))

        reloaded_config = importlib.reload(dataset_config_module)

        assert reloaded_config.DEFAULT_DATASET_ASSET_ROOT == dataset_root
    importlib.reload(dataset_config_module)


def test_catalog_dataset_provider_uses_resource_catalog_voc_paths(tmp_path: Path) -> None:
    dataset_root = tmp_path / "server_voc"
    _make_rgb_image(dataset_root / "images" / "000001.jpg")
    _write_voc_csv(dataset_root / "annotations" / "voc2007_eval.csv", "000001")
    catalog_path = tmp_path / "resource_catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "datasets": {
                    "voc2007": {
                        "type": "voc",
                        "num_classes": 20,
                        "root": str(dataset_root),
                        "default_split": "eval",
                        "images_dir": "images",
                        "annotation_csv": "annotations/voc2007_{split}.csv",
                        "labels_dir_candidates": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    catalog = dataset_config_module.build_default_dataset_catalog(resource_catalog_path=catalog_path)
    provider = CatalogDatasetProvider(catalog=catalog, default_batch_size=1)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="voc2007",
        input_size=(32, 32),
        extra_params={"batch_size": 1},
    )

    batch = next(iter(provider.get_dataloader(dataset_name="voc2007", batch_size=1, request=request)))

    assert batch["inputs"].shape == (1, 3, 32, 32)
    _assert_batch_is_multihot(batch, expected_shape=(1, 20))
    assert batch["paths"] == ["000001.jpg"]


def _assert_batch_is_multihot(batch: dict[str, object], *, expected_shape: tuple[int, int]) -> None:
    labels = batch["labels"]
    assert isinstance(labels, torch.Tensor)
    assert labels.shape == expected_shape
    assert torch.all((labels == 0) | (labels == 1))


def test_catalog_dataset_provider_loads_all_supported_datasets(tmp_path: Path) -> None:
    _build_minimal_voc(tmp_path, "voc2007")
    _build_minimal_voc(tmp_path, "voc2012")
    _build_minimal_nuswide(tmp_path)
    _build_minimal_coco(tmp_path)

    provider = CatalogDatasetProvider(asset_root=tmp_path, default_batch_size=1)

    requests = [
        AttackRequest(
            attack_name="fgsm",
            model_name="dummy",
            dataset_name="voc2007",
            input_size=(32, 32),
            extra_params={"dataset_split": "test", "batch_size": 1},
        ),
        AttackRequest(
            attack_name="fgsm",
            model_name="dummy",
            dataset_name="voc2012",
            input_size=(32, 32),
            extra_params={"dataset_split": "val", "batch_size": 1},
        ),
        AttackRequest(
            attack_name="fgsm",
            model_name="dummy",
            dataset_name="nuswide",
            input_size=(32, 32),
            extra_params={"dataset_split": "val", "batch_size": 1},
        ),
        AttackRequest(
            attack_name="fgsm",
            model_name="dummy",
            dataset_name="coco",
            input_size=(32, 32),
            extra_params={"dataset_split": "val", "batch_size": 1},
        ),
    ]

    expected_num_classes = {
        "voc2007": 20,
        "voc2012": 20,
        "nuswide": 81,
        "coco": 3,
    }
    for request in requests:
        dataloader = provider.get_dataloader(
            dataset_name=request.dataset_name or "",
            batch_size=1,
            request=request,
        )
        batch = next(iter(dataloader))
        inputs = batch["inputs"]
        assert isinstance(inputs, torch.Tensor)
        assert inputs.shape == (1, 3, 32, 32)
        _assert_batch_is_multihot(
            batch,
            expected_shape=(1, expected_num_classes[request.dataset_name or ""]),
        )

        # get_batch uses the same dataloader path and should return a cleaned multi-hot target.
        runtime_batch = provider.get_batch(request=request)
        _assert_batch_is_multihot(
            runtime_batch,
            expected_shape=(1, expected_num_classes[request.dataset_name or ""]),
        )


def test_catalog_dataset_provider_supports_random_sample_count(tmp_path: Path) -> None:
    image_names = ["000001", "000002", "000003", "000004", "000005"]
    _build_multi_voc(tmp_path, "voc2007", image_names)
    provider = CatalogDatasetProvider(asset_root=tmp_path, default_batch_size=2)
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="voc2007",
        input_size=(32, 32),
        seed=123,
        extra_params={"dataset_split": "test", "batch_size": 2, "sample_count": 3},
    )

    dataloader = provider.get_dataloader(
        dataset_name=request.dataset_name or "",
        batch_size=2,
        request=request,
    )

    batches = list(dataloader)

    assert sum(int(batch["inputs"].shape[0]) for batch in batches) == 3
    assert request.extra_params["_resolved_sample_count"] == 3
    assert request.extra_params["_resolved_dataset_size"] == 5

