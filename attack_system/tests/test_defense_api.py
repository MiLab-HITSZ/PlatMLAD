from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from pydantic import ValidationError

import api
from adv_lib.core.exceptions import TaskCancelledError
from adv_lib.library.defenses import BaseDefense
from adv_lib.library.defenses import create_defense
import adv_lib.library.defenses.ml_ncen as ml_ncen_module
from adv_lib.library.defenses.ml_ncen import (
    MLADPDefense,
    MLGALDefense,
    MLGPMRDefense,
    MLNCEnDefense,
    adp_log_det,
    ensemble_entropy,
    get_ncen_reg_term,
)
from adv_lib.library.models.config import ModelVariantConfig


@pytest.fixture(autouse=True)
def _reset_task_store() -> None:
    api.TASK_STORE.clear()
    api.TASK_CANCEL_EVENTS.clear()


def test_get_config_includes_defenses() -> None:
    client = TestClient(api.app)
    response = client.get("/api/config")
    assert response.status_code == 200
    payload = response.json()
    assert "defenses" in payload
    assert isinstance(payload["defenses"], list)
    defense_values = [d["value"] for d in payload["defenses"]]
    assert "ml_ncen" in defense_values
    assert "ml_gpmr" in defense_values
    assert "ml_gal" in defense_values
    assert "ml_adp" in defense_values


@pytest.mark.parametrize(
    ("defense_name", "expected_type"),
    [
        ("ml_gpmr", MLGPMRDefense),
        ("ml_gal", MLGALDefense),
        ("ml_adp", MLADPDefense),
    ],
)
def test_new_defenses_are_registered(defense_name: str, expected_type: type[BaseDefense]) -> None:
    assert isinstance(create_defense(defense_name), expected_type)


def test_create_defense_task_uses_background_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_runner(task_id: str, payload: dict[str, object]) -> None:
        api.TASK_STORE[task_id]["status"] = "succeeded"
        api.TASK_STORE[task_id]["updated_at"] = time.time()
        api.TASK_STORE[task_id]["result"] = {
            "best_mAP": 85.5,
            "best_epoch": 10,
            "saved_files": ["/tmp/0_model_best.pth.tar"],
            "request": payload,
        }

    monkeypatch.setattr(api, "_run_defense_task", fake_runner)
    client = TestClient(api.app)

    response = client.post(
        "/api/defense",
        json={
            "defense_name": "ml_ncen",
            "model_name": "mlgcn",
            "dataset_name": "voc2007",
            "epochs": 2,
            "batch_size": 4,
            "save_path": "/tmp/ncen_test",
        },
    )
    assert response.status_code == 200
    task_id = response.json()["task_id"]

    status_response = client.get(f"/api/tasks/{task_id}")
    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["status"] == "succeeded"
    assert status_payload["result"]["best_mAP"] == 85.5
    assert status_payload["result"]["request"]["defense_name"] == "ml_ncen"


def test_cancel_defense_task_sets_cancelling_status() -> None:
    task_id = "running-defense-task"
    api.TASK_CANCEL_EVENTS[task_id] = api.threading.Event()
    api.TASK_STORE[task_id] = {
        "task_id": task_id,
        "status": "running",
        "request": {"defense_name": "ml_ncen", "epochs": 10, "batch_size": 4},
        "progress": {
            "current_step": 2,
            "total_steps": 10,
            "batch_size": 4,
            "parallel_image_count": 4,
            "progress_percent": 20.0,
            "mode": "epochs",
        },
        "result": None,
        "error": None,
        "events": [],
    }
    client = TestClient(api.app)

    response = client.post(f"/api/tasks/{task_id}/cancel")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "cancelling"
    assert api.TASK_CANCEL_EVENTS[task_id].is_set()


def test_defense_package_exports_base_defense() -> None:
    assert BaseDefense.__name__ == "BaseDefense"


def test_defense_payload_rejects_empty_save_path() -> None:
    with pytest.raises(ValidationError):
        api.DefenseTaskPayload(
            defense_name="ml_ncen",
            model_name="mlgcn",
            dataset_name="voc2012",
            save_path="",
        )


def test_defense_payload_defaults_to_single_process_workers() -> None:
    payload = api.DefenseTaskPayload(
        defense_name="ml_ncen",
        model_name="mlgcn",
        dataset_name="voc2012",
        save_path="/tmp/ncen_test",
    )

    assert payload.workers == 0
    assert MLNCEnDefense.parameter_schema["workers"]["default"] == 0


def test_defense_payload_accepts_new_regularization_weights() -> None:
    payload = api.DefenseTaskPayload(
        defense_name="ml_gpmr",
        model_name="mlliw",
        dataset_name="voc2012",
        save_path="/tmp/gpmr_test",
        div_weight=0.2,
        eq_weight=5.0,
        proj_weight=0.3,
        entropy_weight=1.5,
        det_weight=0.25,
    )

    assert payload.div_weight == 0.2
    assert payload.eq_weight == 5.0
    assert payload.proj_weight == 0.3
    assert payload.entropy_weight == 1.5
    assert payload.det_weight == 0.25


@pytest.mark.parametrize("defense_name", ["ml_gpmr", "ml_gal", "ml_adp"])
def test_reference_ensemble_defenses_support_mlgcn(defense_name: str) -> None:
    defense = create_defense(defense_name)

    assert "mlgcn" in defense.supported_model_names


def test_mlncen_configures_file_system_sharing_for_worker_dataloaders(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    monkeypatch.setattr(torch.multiprocessing, "get_all_sharing_strategies", lambda: {"file_descriptor", "file_system"})
    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: "file_descriptor")
    monkeypatch.setattr(torch.multiprocessing, "set_sharing_strategy", calls.append)

    MLNCEnDefense.configure_worker_sharing_strategy(workers=2)

    assert calls == ["file_system"]


def test_mlncen_resolves_comma_separated_cuda_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    devices = MLNCEnDefense.resolve_devices("cuda:0, cuda:1")

    assert [str(device) for device in devices] == ["cuda:0", "cuda:1"]


def test_mlncen_falls_back_to_cpu_when_cuda_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    devices = MLNCEnDefense.resolve_devices("cuda:0,cuda:1")

    assert devices == [torch.device("cpu")]


def test_mlncen_assigns_submodels_to_devices_round_robin() -> None:
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]

    assigned = MLNCEnDefense.assign_model_devices(devices, model_num=5)

    assert [str(device) for device in assigned] == ["cuda:0", "cuda:1", "cuda:0", "cuda:1", "cuda:0"]


def test_mlncen_moves_mlgcn_inputs_to_model_device() -> None:
    image_batch = torch.zeros(1, 3, 4, 4)
    word_vectors = torch.zeros(1, 20, 300)
    inputs = (image_batch, ["sample.jpg"], word_vectors)

    feature, inp = MLNCEnDefense.move_inputs_to_device(inputs, torch.device("cpu"))

    assert feature.device == torch.device("cpu")
    assert inp.device == torch.device("cpu")
    assert feature.shape == image_batch.shape
    assert inp.shape == word_vectors.shape


def test_ncen_reg_term_uses_requested_aggregate_device() -> None:
    grads = [
        torch.ones(1, 2, 2, requires_grad=True),
        torch.full((1, 2, 2), 2.0, requires_grad=True),
    ]

    reg_cos, reg_norm = get_ncen_reg_term(grads, model_num=2, aggregate_device=torch.device("cpu"))

    assert reg_cos.device == torch.device("cpu")
    assert reg_norm.device == torch.device("cpu")


def test_adp_helpers_are_finite_and_support_dynamic_model_count() -> None:
    probabilities = torch.tensor(
        [
            [0.8, 0.2, 0.7, 0.3],
            [0.1, 0.9, 0.2, 0.8],
        ],
        dtype=torch.float32,
    )
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    mask = torch.ones_like(target)

    entropy = ensemble_entropy(probabilities, class_num=2, model_num=2)
    log_dets = adp_log_det(target, probabilities, model_num=2, class_num=2, mask=mask)

    assert entropy.shape == (2,)
    assert log_dets.shape == (2,)
    assert torch.isfinite(entropy).all()
    assert torch.isfinite(log_dets).all()


class TinyDefenseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3 * 4 * 4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(inputs.view(inputs.size(0), -1))


class TinyMLGCNLikeDefenseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3 * 4 * 4, 2)
        self.received_word_vectors = False

    def forward(self, inputs: torch.Tensor, word_vectors: torch.Tensor) -> torch.Tensor:
        self.received_word_vectors = True
        graph_context = word_vectors.mean(dim=2)
        return self.fc(inputs.view(inputs.size(0), -1)) + 0.01 * graph_context

    def get_config_optim(self, lr: float, lrp: float) -> list[dict[str, object]]:
        del lr, lrp
        return [{"params": self.parameters()}]


@pytest.mark.parametrize("defense_cls", [MLGPMRDefense, MLGALDefense, MLADPDefense])
def test_reference_liw_defenses_train_one_tiny_batch(defense_cls: type[MLNCEnDefense]) -> None:
    torch.manual_seed(123)
    models = [TinyDefenseModel(), TinyDefenseModel()]
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in models]
    train_loader = [
        (
            torch.randn(2, 3, 4, 4),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        )
    ]

    loss = defense_cls()._train_epoch(
        model_list=models,
        optimizer_list=optimizers,
        train_loader=train_loader,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_devices=[torch.device("cpu"), torch.device("cpu")],
        model_num=2,
        para_norm=0.06,
        para_cos=0.06,
        reporter=api.MemoryReporter(),
        cancel_event=None,
        epoch=1,
        total_epochs=1,
    )

    assert loss == pytest.approx(loss)


def test_mlncen_train_epoch_reports_batch_level_progress() -> None:
    torch.manual_seed(123)
    models = [TinyDefenseModel(), TinyDefenseModel()]
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in models]
    train_loader = [
        (
            torch.randn(2, 3, 4, 4),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        ),
        (
            torch.randn(2, 3, 4, 4),
            torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        ),
    ]
    reporter = api.MemoryReporter()

    MLNCEnDefense()._train_epoch(
        model_list=models,
        optimizer_list=optimizers,
        train_loader=train_loader,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_devices=[torch.device("cpu"), torch.device("cpu")],
        model_num=2,
        para_norm=0.06,
        para_cos=0.06,
        reporter=reporter,
        cancel_event=None,
        epoch=1,
        total_epochs=2,
    )

    progress_records = [
        record["progress"]
        for record in reporter.step_records
        if isinstance(record, dict) and isinstance(record.get("progress"), dict)
    ]

    assert [progress["mode"] for progress in progress_records] == ["defense_batches", "defense_batches"]
    assert [progress["current_batch"] for progress in progress_records] == [1, 2]
    assert [progress["total_batches"] for progress in progress_records] == [2, 2]
    assert progress_records[-1]["progress_percent"] == pytest.approx(50.0)


@pytest.mark.parametrize("defense_cls", [MLGPMRDefense, MLGALDefense, MLADPDefense])
def test_reference_ensemble_defenses_train_one_mlgcn_wrapped_batch(
    defense_cls: type[MLNCEnDefense],
) -> None:
    torch.manual_seed(123)
    models = [TinyMLGCNLikeDefenseModel(), TinyMLGCNLikeDefenseModel()]
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01) for model in models]
    image_batch = torch.randn(2, 3, 4, 4)
    word_vectors = torch.randn(2, 2, 3)
    train_loader = [
        (
            (image_batch, ["a.jpg", "b.jpg"], word_vectors),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        )
    ]

    loss = defense_cls()._train_epoch(
        model_list=models,
        optimizer_list=optimizers,
        train_loader=train_loader,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_devices=[torch.device("cpu"), torch.device("cpu")],
        model_num=2,
        para_norm=0.06,
        para_cos=0.06,
        reporter=api.MemoryReporter(),
        cancel_event=None,
        epoch=1,
        total_epochs=1,
    )

    assert loss == pytest.approx(loss)
    assert all(model.received_word_vectors for model in models)


def test_mlncen_evaluate_counts_zero_labels_as_negatives_for_map() -> None:
    class BadRankingModel(torch.nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            del inputs
            return torch.tensor([[0.0, 10.0], [10.0, 0.0]])

    val_loader = [
        (
            torch.zeros(2, 3, 4, 4),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        )
    ]

    _, mAP = MLNCEnDefense()._evaluate(
        model_list=[BadRankingModel()],
        val_loader=val_loader,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_devices=[torch.device("cpu")],
        model_num=1,
        reporter=api.MemoryReporter(),
        cancel_event=None,
        epoch=1,
        total_epochs=1,
    )

    assert mAP == pytest.approx(50.0)


def test_mlncen_preserves_clean_zero_one_labels() -> None:
    target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])

    target_bce, mask_positive, mask_negative, bce_mask = MLNCEnDefense.prepare_multilabel_targets(target)

    assert torch.equal(target_bce, target)
    assert torch.equal(mask_positive, torch.tensor([[1.0, 0.0, 1.0, 0.0]]))
    assert torch.equal(mask_negative, torch.tensor([[0.0, 1.0, 0.0, 1.0]]))
    assert torch.equal(bce_mask, torch.ones_like(target))


def test_mlncen_ignores_raw_voc_difficult_labels() -> None:
    target = torch.tensor([[1.0, -1.0, 0.0]])

    target_bce, mask_positive, mask_negative, bce_mask = MLNCEnDefense.prepare_multilabel_targets(target)

    assert torch.equal(target_bce, torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.equal(mask_positive, torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.equal(mask_negative, torch.tensor([[0.0, 1.0, 0.0]]))
    assert torch.equal(bce_mask, torch.tensor([[1.0, 1.0, 0.0]]))


def test_mlncen_extracts_inputs_and_target_from_raw_dataset_batch() -> None:
    image_batch = torch.zeros(1, 3, 4, 4)
    target_batch = torch.zeros(1, 20)
    batch = (image_batch, target_batch, ["sample.jpg"])

    inputs, target = MLNCEnDefense.extract_inputs_and_target(batch)

    assert inputs is image_batch
    assert target is target_batch


def test_mlncen_extracts_inputs_and_target_from_mlgcn_wrapped_batch() -> None:
    image_batch = torch.zeros(1, 3, 4, 4)
    word_vectors = torch.zeros(1, 20, 300)
    target_batch = torch.zeros(1, 20)
    batch = ((image_batch, ["sample.jpg"], word_vectors), target_batch)

    inputs, target = MLNCEnDefense.extract_inputs_and_target(batch)

    assert inputs is batch[0]
    assert target is target_batch


def test_mlncen_train_epoch_raises_when_cancelled() -> None:
    defense = MLNCEnDefense()
    cancel_event = api.threading.Event()
    cancel_event.set()
    train_loader = [((torch.zeros(1, 3, 4, 4), "sample.jpg", torch.zeros(1, 20, 300)), torch.zeros(1, 20))]

    with pytest.raises(TaskCancelledError):
        defense._train_epoch(
            model_list=[],
            optimizer_list=[],
            train_loader=train_loader,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            model_num=0,
            para_norm=0.06,
            para_cos=0.06,
            reporter=api.MemoryReporter(),
            cancel_event=cancel_event,
            epoch=1,
            total_epochs=2,
        )


def test_mlncen_treats_checkpoint_as_optional_warm_start(tmp_path) -> None:
    builtin_path = tmp_path / "builtin.pth.tar"
    user_path = tmp_path / "user.pth.tar"
    config = ModelVariantConfig(
        model_name="mlgcn",
        dataset_name="voc2012",
        num_classes=20,
        builtin_checkpoint_path=builtin_path,
    )

    assert MLNCEnDefense.resolve_initial_checkpoint_path(config, None) is None
    assert MLNCEnDefense.resolve_initial_checkpoint_path(config, str(user_path)) == user_path.resolve()


def test_mlncen_builds_mlgcn_models_without_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    def fail_if_checkpoint_loaded(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("checkpoint should not be loaded when checkpoint_path is omitted")

    monkeypatch.setattr(MLNCEnDefense, "_load_checkpoint_state_dict", staticmethod(fail_if_checkpoint_loaded))
    monkeypatch.setattr(
        ml_ncen_module,
        "build_mlgcn_backbone",
        lambda **kwargs: TinyMLGCNLikeDefenseModel(),
    )
    config = SimpleNamespace(
        num_classes=2,
        adj_path=tmp_path / "adj.pkl",
        word_vec_path=tmp_path / "glove_word2vec.pkl",
        graph_threshold=0.4,
    )

    model_list, optimizer_list, scheduler_list, model_devices = MLNCEnDefense()._build_models(
        model_name="mlgcn",
        model_config=config,
        devices=[torch.device("cpu")],
        model_num=2,
        lr=0.01,
        lrp=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        epoch_step=[40],
        checkpoint_path=None,
    )

    assert len(model_list) == 2
    assert len(optimizer_list) == 2
    assert len(scheduler_list) == 2
    assert model_devices == [torch.device("cpu"), torch.device("cpu")]


def test_mlncen_loads_warm_start_checkpoint_when_provided(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    checkpoint_path = tmp_path / "warm_start.pth.tar"
    loaded_paths: list[Path] = []

    monkeypatch.setattr(
        MLNCEnDefense,
        "_load_checkpoint_state_dict",
        staticmethod(lambda path, **kwargs: {"fc.weight": torch.zeros(2, 48)}),
    )

    def record_loaded_model(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], path: Path) -> None:
        del model, state_dict
        loaded_paths.append(path)

    monkeypatch.setattr(MLNCEnDefense, "_load_compatible_state_dict", staticmethod(record_loaded_model))
    monkeypatch.setattr(
        ml_ncen_module,
        "build_mlgcn_backbone",
        lambda **kwargs: TinyMLGCNLikeDefenseModel(),
    )
    config = SimpleNamespace(
        num_classes=2,
        adj_path=tmp_path / "adj.pkl",
        word_vec_path=tmp_path / "glove_word2vec.pkl",
        graph_threshold=0.4,
    )

    MLNCEnDefense()._build_models(
        model_name="mlgcn",
        model_config=config,
        devices=[torch.device("cpu")],
        model_num=2,
        lr=0.01,
        lrp=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        epoch_step=[40],
        checkpoint_path=checkpoint_path,
    )

    assert loaded_paths == [checkpoint_path, checkpoint_path]
