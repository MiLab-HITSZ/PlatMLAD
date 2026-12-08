import pytest


torch = pytest.importorskip("torch")

import adv_lib.engine.reporter as reporter_module
import adv_lib.library.attacks.black_box_decision as black_box_decision_module
from adv_lib import AttackEngine, AttackRequest
from adv_lib.core.exceptions import TaskCancelledError, ValidationError
from adv_lib.engine.evaluator import BaseSuccessEvaluator
from adv_lib.engine.reporter import MemoryReporter
from adv_lib.library.providers.dummy_dataset_provider import DummyDatasetProvider
from adv_lib.library.providers.dummy_model_provider import DummyModelProvider


class _AlwaysSuccessEvaluator(BaseSuccessEvaluator):
    def evaluate(self, *, clean_logits, adv_logits, labels, request, batch):
        del clean_logits, labels, request, batch
        return torch.ones(adv_logits.shape[0], device=adv_logits.device, dtype=torch.bool)


def test_engine_returns_structured_result() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="pgd",
        model_name="dummy",
        dataset_name="dummy",
        epsilon=8 / 255,
        step_size=2 / 255,
        max_iters=3,
        random_start=True,
    )

    result = engine.run(request)

    assert result.attack_name == "pgd"
    assert result.adv_examples.shape == result.clean_examples.shape
    assert len(result.losses) == 3
    assert 0.0 <= result.success_rate <= 1.0
    assert "success_rate" in result.metrics
    assert "linf_mean" in result.perturbation_norms
    assert "l2_mean" in result.perturbation_norms
    assert "l1_mean" in result.perturbation_norms
    assert "l0_mean" in result.perturbation_norms
    assert "rmsd_mean" in result.perturbation_norms
    summary = result.to_summary_dict()
    assert "linf" not in summary["perturbation_norms"]
    assert "l2" not in summary["perturbation_norms"]


def test_boundary_attack_marks_samples_above_l2_threshold_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    monkeypatch.setattr(
        black_box_decision_module.BoundaryAttack,
        "_find_initial_sample",
        lambda self, **kwargs: kwargs["original"].detach().clone(),
    )
    monkeypatch.setattr(
        black_box_decision_module,
        "_boundary_attack_core",
        lambda **kwargs: (50.0, 5, kwargs["target_sample"] + 1.0),
    )
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
        success_evaluator=_AlwaysSuccessEvaluator(),
    )
    request = AttackRequest(
        attack_name="boundary_attack",
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=2,
        device="cpu",
        seed=123,
        extra_params={
            "batch_size": 1,
            "sample_count": 1,
            "max_queries": 20,
            "init_attempts": 5,
            "l2_threshold": 40.0,
        },
    )

    result = engine.run(request)

    assert result.success_rate == 0.0
    assert not torch.equal(result.adv_examples, result.clean_examples)
    assert result.perturbation_norms.get("l2_mean") is None


def test_move_batch_to_device_preserves_string_metadata() -> None:
    batch = {
        "inputs": torch.zeros((1, 1, 4, 4)),
        "labels": torch.zeros((1, 3)),
        "paths": ["sample_0001.jpg"],
    }

    moved = AttackEngine._move_batch_to_device(batch, torch.device("cpu"))

    assert isinstance(moved["inputs"], torch.Tensor)
    assert isinstance(moved["labels"], torch.Tensor)
    assert moved["paths"] == ["sample_0001.jpg"]


def test_apply_target_strategy_builds_hide_all_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "hide_all"},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    assert torch.equal(moved["target_labels"], torch.zeros_like(batch["labels"]))


def test_apply_target_strategy_builds_show_all_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "show_all"},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    assert torch.equal(moved["target_labels"], torch.ones_like(batch["labels"]))


def test_apply_target_strategy_rejects_unimplemented_random_mode() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "single_add_random"},
    )

    with pytest.raises(ValidationError, match="暂未实现"):
        engine._apply_target_strategy(batch=batch, request=request)


def test_apply_target_strategy_builds_hide_single_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        seed=0,
        extra_params={"target_strategy": "hide_single"},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    target = moved["target_labels"]
    assert target.shape == batch["labels"].shape
    # 恰好隐藏一个正标签，其余标签保持不变
    assert int((batch["labels"] - target).sum().item()) == 1
    assert int(target.sum().item()) == 2


def test_apply_target_strategy_hide_single_requires_two_positives() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 0.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "hide_single"},
    )

    with pytest.raises(ValidationError, match="两个正标签"):
        engine._apply_target_strategy(batch=batch, request=request)


def test_apply_target_strategy_builds_random_flip_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0, 0.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        seed=0,
        extra_params={"target_strategy": "random_flip"},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    target = moved["target_labels"][0]
    labels = batch["labels"][0]
    assert int((target != labels).sum().item()) == 2
    assert int(target.sum().item()) == int(labels.sum().item())


def test_apply_target_strategy_builds_extreme_flip_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "extreme_flip"},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    assert moved["target_labels"].tolist() == [[0.0, 1.0, 0.0]]


def test_apply_target_strategy_builds_label_reduction_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "label_reduction", "target_label_index": 2},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    assert moved["target_labels"].tolist() == [[1.0, 0.0, 0.0]]


def test_apply_target_strategy_label_reduction_requires_label_present() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "label_reduction", "target_label_index": 1},
    )

    with pytest.raises(ValidationError, match="包含指定标签"):
        engine._apply_target_strategy(batch=batch, request=request)


def test_apply_target_strategy_builds_label_augmentation_targets() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    batch = {"labels": torch.tensor([[1.0, 0.0, 1.0]])}
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        extra_params={"target_strategy": "label_augmentation", "target_label_index": 1},
    )

    moved = engine._apply_target_strategy(batch=batch, request=request)

    assert moved["target_labels"].tolist() == [[1.0, 1.0, 1.0]]


def test_engine_raises_when_task_is_cancelled() -> None:
    cancel_event = __import__("threading").Event()
    cancel_event.set()
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="pgd",
        model_name="dummy",
        dataset_name="dummy",
        epsilon=8 / 255,
        step_size=2 / 255,
        max_iters=3,
        extra_params={"cancel_event": cancel_event},
    )

    with pytest.raises(TaskCancelledError, match="已取消"):
        engine.run(request)


def test_engine_processes_all_batches_when_sample_count_exceeds_batch_size() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="pgd",
        model_name="dummy",
        dataset_name="dummy",
        epsilon=8 / 255,
        step_size=2 / 255,
        max_iters=2,
        extra_params={"batch_size": 2, "sample_count": 5},
    )

    result = engine.run(request)

    assert result.processed_image_count == 5
    assert result.processed_batch_count == 3
    assert result.total_batch_count == 3
    assert len(result.losses) == 2
    assert len(result.batch_previews) == 3


def test_ml_cw_requires_targeted_mode() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_cw",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="untargeted",
        norm="L2",
        max_iters=2,
        extra_params={"binary_search_steps": 1},
    )

    with pytest.raises(ValidationError, match="targeted"):
        engine.run(request)


def test_ml_cw_requires_l2_norm() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_cw",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        norm="L_inf",
        max_iters=2,
        extra_params={"binary_search_steps": 1, "target_strategy": "hide_all"},
    )

    with pytest.raises(ValidationError, match="L2"):
        engine.run(request)


def test_ml_cw_runs_when_targeted_and_l2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_cw",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        norm="L2",
        max_iters=3,
        device="cpu",
        extra_params={
            "batch_size": 2,
            "sample_count": 2,
            "binary_search_steps": 2,
            "learning_rate": 0.01,
            "initial_const": 10.0,
            "confidence": 0.0,
            "target_strategy": "hide_all",
        },
    )

    result = engine.run(request)

    assert result.attack_name == "ml_cw"
    assert len(result.losses) == 2
    assert result.processed_image_count == 2


def test_ml_deepfool_requires_targeted_mode() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_deepfool",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="untargeted",
        norm="L2",
        max_iters=2,
    )

    with pytest.raises(ValidationError, match="targeted"):
        engine.run(request)


def test_ml_deepfool_runs_when_targeted_and_l2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_deepfool",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        norm="L2",
        max_iters=3,
        device="cpu",
        extra_params={
            "batch_size": 2,
            "sample_count": 2,
            "target_strategy": "hide_all",
        },
    )

    result = engine.run(request)

    assert result.attack_name == "ml_deepfool"
    assert len(result.losses) >= 1
    assert result.processed_image_count == 2


def test_ml_jsma_requires_targeted_mode() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_jsma",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="untargeted",
        norm="L0",
        extra_params={"gamma": 2},
    )

    with pytest.raises(ValidationError, match="targeted"):
        engine.run(request)


def test_ml_jsma_runs_when_targeted_and_l0(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="ml_jsma",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        norm="L0",
        device="cpu",
        extra_params={
            "batch_size": 2,
            "sample_count": 2,
            "theta": 0.1,
            "gamma": 2,
            "target_strategy": "hide_all",
        },
    )

    result = engine.run(request)

    assert result.attack_name == "ml_jsma"
    assert len(result.losses) >= 1
    assert result.processed_image_count == 2


@pytest.mark.parametrize(
    ("attack_name", "extra_params"),
    [
        ("boundary_attack", {"max_queries": 20, "init_attempts": 5}),
        ("hsja", {"max_queries": 40, "early_stop_threshold": 5.0, "init_num_evals": 4, "max_num_evals": 6}),
        ("geoda", {"max_queries": 300, "sub_dim": 2, "grad_estimator_batch_size": 10, "tol": 0.1}),
    ],
)
def test_black_box_reference_adapter_runs_minimal_cpu(
    monkeypatch: pytest.MonkeyPatch,
    attack_name: str,
    extra_params: dict[str, int | float],
) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=2,
        device="cpu",
        seed=123,
        extra_params={
            "batch_size": 1,
            "sample_count": 1,
            **extra_params,
        },
    )

    result = engine.run(request)

    assert result.attack_name == attack_name
    assert result.processed_image_count == 1
    assert len(result.losses) >= 1
    assert result.adv_examples.shape == result.clean_examples.shape
    progress_records = [
        record.get("progress")
        for record in engine.reporter.step_records
        if isinstance(record.get("progress"), dict)
    ]
    assert progress_records
    assert progress_records[-1]["mode"] == "queries"


def test_query_progress_resets_when_starting_next_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")

    def fake_geoda_attack(self, x_orig, target_label, clean_label=None, init_adv=None):
        del target_label, clean_label
        if self.progress_callback is not None:
            self.progress_callback(5, None)
        return x_orig.detach().clone(), 5

    monkeypatch.setattr(black_box_decision_module._GeoDAMultiLabelAdapted, "attack", fake_geoda_attack)
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="geoda",
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=1,
        device="cpu",
        extra_params={
            "batch_size": 1,
            "sample_count": 2,
            "max_queries": 300,
            "sub_dim": 2,
        },
    )

    engine.run(request)

    progress_records = [
        record.get("progress")
        for record in engine.reporter.step_records
        if isinstance(record.get("progress"), dict)
    ]
    second_batch_start = [
        progress
        for progress in progress_records
        if progress["mode"] == "queries" and progress["current_batch"] == 2 and progress["current_query"] == 0
    ]
    assert second_batch_start


def test_query_progress_reports_current_batch_loss_without_cross_batch_average(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    distances = iter([10.0, 20.0])

    def fake_geoda_attack(self, x_orig, target_label, clean_label=None, init_adv=None):
        del target_label, clean_label
        current_distance = next(distances)
        if self.progress_callback is not None:
            self.progress_callback(5, current_distance)
        return x_orig.detach().clone(), 7

    monkeypatch.setattr(black_box_decision_module._GeoDAMultiLabelAdapted, "attack", fake_geoda_attack)
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="geoda",
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=1,
        device="cpu",
        extra_params={
            "batch_size": 1,
            "sample_count": 2,
            "max_queries": 300,
            "sub_dim": 2,
        },
    )

    engine.run(request)

    query_loss_records = [
        record
        for record in engine.reporter.step_records
        if isinstance(record.get("progress"), dict)
        and record["progress"].get("mode") == "queries"
        and record["progress"].get("current_query") == 5
    ]
    assert [record["loss"] for record in query_loss_records] == [10.0, 20.0]


def test_query_attacks_report_cumulative_average_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    queries_by_batch = iter([3, 9])

    def fake_geoda_attack(self, x_orig, target_label, clean_label=None, init_adv=None):
        del self, target_label, clean_label
        return x_orig.detach().clone(), next(queries_by_batch)

    monkeypatch.setattr(black_box_decision_module._GeoDAMultiLabelAdapted, "attack", fake_geoda_attack)
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="geoda",
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=1,
        device="cpu",
        extra_params={
            "batch_size": 1,
            "sample_count": 2,
            "max_queries": 300,
            "sub_dim": 2,
        },
    )

    result = engine.run(request)

    assert result.metrics["queries_mean"] == 6.0
    query_mean_metrics = [
        record["metric"]
        for record in engine.reporter.step_records
        if record.get("metric", {}).get("name") == "queries_mean"
        and record["metric"].get("step") is not None
    ]
    assert [metric["value"] for metric in query_mean_metrics] == [3.0, 6.0]


def test_hsja_query_progress_reports_realtime_l2_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")

    def fake_hsja_attack(**kwargs):
        progress_callback = kwargs["progress_callback"]
        progress_callback(4, 1.25)
        progress_callback(9, 0.75)
        return kwargs["sample"], 9

    monkeypatch.setattr(black_box_decision_module, "_hsja_multilabel_adapted", fake_hsja_attack)
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name="hsja",
        model_name="dummy",
        dataset_name="dummy",
        norm="L2",
        max_iters=2,
        device="cpu",
        extra_params={
            "batch_size": 1,
            "sample_count": 1,
            "max_queries": 40,
            "early_stop_threshold": 5.0,
            "init_num_evals": 4,
            "max_num_evals": 6,
        },
    )

    engine.run(request)

    query_loss_records = [
        record
        for record in engine.reporter.step_records
        if isinstance(record.get("progress"), dict)
        and record["progress"].get("mode") == "queries"
        and record.get("step") in {4, 9}
    ]
    query_loss_points = [(record["step"], record["loss"]) for record in query_loss_records]
    assert (4, 1.25) in query_loss_points
    assert (9, 0.75) in query_loss_points


@pytest.mark.parametrize(
    ("attack_name", "norm", "extra_params", "message"),
    [
        ("hsja", "L2", {"max_queries": 40, "init_num_evals": 4, "max_num_evals": 6}, "early_stop_threshold"),
        (
            "hsja",
            "L_inf",
            {"max_queries": 40, "early_stop_threshold": 1.5, "init_num_evals": 4, "max_num_evals": 6},
            r"\[0, 1\]",
        ),
        ("qeba", "L2", {"max_queries": 40, "init_num_evals": 1, "max_num_evals": 2, "low_dim_size": 2}, "early_stop_threshold"),
        (
            "qeba",
            "L_inf",
            {"max_queries": 40, "early_stop_threshold": 1.5, "init_num_evals": 1, "max_num_evals": 2, "low_dim_size": 2},
            r"\[0, 1\]",
        ),
    ],
)
def test_hsja_style_attacks_validate_norm_early_stop_threshold(
    attack_name: str,
    norm: str,
    extra_params: dict[str, int | float],
    message: str,
) -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        norm=norm,
        max_iters=1,
        device="cpu",
        extra_params={
            "batch_size": 1,
            "sample_count": 1,
            **extra_params,
        },
    )

    with pytest.raises(ValidationError, match=message):
        engine.run(request)


@pytest.mark.parametrize(
    ("attack_name", "norm", "max_iters", "extra_params"),
    [
        ("mlae_sba", "L_inf", 2, {"max_queries": 6, "max_changes": 5, "simba_seed": 123}),
        ("mlae_sq", "L_inf", 2, {"max_queries": 4, "p_init": 0.05}),
        (
            "mlae_zoo",
            "L2",
            1,
            {
                "max_queries": 4,
                "grad_estimator_batch_size": 1,
                "learning_rate": 1.0,
                "initial_const": 1.0,
                "zoo_finite_diff": 0.5,
            },
        ),
        (
            "qeba",
            "L2",
            1,
            {"max_queries": 40, "early_stop_threshold": 5.0, "init_num_evals": 1, "max_num_evals": 2, "low_dim_size": 2},
        ),
        (
            "surfree",
            "L2",
            1,
            {
                "max_queries": 5,
                "surfree_bs_max_iteration": 1,
                "surfree_n_ortho": 2,
                "surfree_t": 1,
            },
        ),
    ],
)
def test_additional_black_box_reference_adapter_runs_minimal_cpu(
    monkeypatch: pytest.MonkeyPatch,
    attack_name: str,
    norm: str,
    max_iters: int,
    extra_params: dict[str, int | float],
) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        norm=norm,
        max_iters=max_iters,
        device="cpu",
        seed=123,
        extra_params={
            "batch_size": 1,
            "sample_count": 1,
            **extra_params,
        },
    )

    result = engine.run(request)

    assert result.attack_name == attack_name
    assert result.processed_image_count == 1
    assert len(result.losses) >= 1
    assert result.adv_examples.shape == result.clean_examples.shape
    progress_records = [
        record.get("progress")
        for record in engine.reporter.step_records
        if isinstance(record.get("progress"), dict)
    ]
    assert progress_records
    assert progress_records[-1]["mode"] == "queries"


@pytest.mark.parametrize("attack_name", ["ml_rank1", "ml_rank2"])
def test_rank_attacks_require_targeted_mode(attack_name: str) -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="untargeted",
        norm="L2",
        max_iters=2,
        extra_params={"binary_search_steps": 1},
    )

    with pytest.raises(ValidationError, match="targeted"):
        engine.run(request)


@pytest.mark.parametrize("attack_name", ["ml_rank1", "ml_rank2"])
def test_rank_attacks_run_when_targeted_and_l2(
    monkeypatch: pytest.MonkeyPatch,
    attack_name: str,
) -> None:
    monkeypatch.setattr(reporter_module, "encode_image_tensor", lambda image: "stub")
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=MemoryReporter(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="targeted",
        norm="L2",
        max_iters=3,
        device="cpu",
        extra_params={
            "batch_size": 2,
            "sample_count": 2,
            "binary_search_steps": 2,
            "learning_rate": 0.01,
            "initial_const": 10.0,
            "target_strategy": "hide_all",
        },
    )

    result = engine.run(request)

    assert result.attack_name == attack_name
    assert len(result.losses) == 2
    assert result.processed_image_count == 2
