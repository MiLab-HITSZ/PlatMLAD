import numpy as np
import pytest


torch = pytest.importorskip("torch")

from adv_lib.core.exceptions import TaskCancelledError  # noqa: E402
from adv_lib.library.attacks.black_box_decision import (  # noqa: E402
    _GeoDAMultiLabelAdapted,
    _boundary_attack_core,
    _hsja_binary_search_batch,
    _hsja_decision_function,
    _hsja_multilabel_adapted,
    _hsja_should_stop_for_distance,
)
from adv_lib.library.attacks.black_box_additional import (  # noqa: E402
    _SurFreeMultiLabelAdapted,
    _qeba_geometric_progression_for_stepsize,
    _square_attack_linf,
    _simba_single,
    _zoo_l2_attack,
)


class _MeanFlipModel(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size = inputs.shape[0]
        mean_values = inputs.reshape(batch_size, -1).mean(dim=1)
        first_label = torch.full_like(mean_values, 0.8)
        second_label = torch.where(mean_values > 0.5, 0.8, 0.2)
        return torch.stack([first_label, second_label], dim=1)


def test_hsja_untargeted_decision_accepts_any_clean_label_change() -> None:
    model = _MeanFlipModel()
    params = {
        "clip_min": 0.0,
        "clip_max": 1.0,
        "target_label": None,
        "zero_label": np.array([[0, 0]]),
        "clean_label": np.array([[1, 0]]),
    }
    images = np.array(
        [
            [[[0.0]]],
            [[[1.0]]],
        ],
        dtype=np.float32,
    )

    decisions = _hsja_decision_function(
        model=model,
        images=images,
        params=params,
        device=torch.device("cpu"),
    )

    assert decisions.tolist() == [0, 1]


def test_hsja_binary_search_verifies_any_clean_label_change() -> None:
    model = _MeanFlipModel()
    params = {
        "clip_min": 0.0,
        "clip_max": 1.0,
        "constraint": "l2",
        "theta": 0.1,
        "shape": (1, 1, 1),
        "target_label": None,
        "zero_label": np.array([[0, 0]]),
        "clean_label": np.array([[1, 0]]),
    }

    _, _, _, is_adv = _hsja_binary_search_batch(
        original_image=np.zeros((1, 1, 1), dtype=np.float32),
        perturbed_images=np.ones((1, 1, 1, 1), dtype=np.float32),
        model=model,
        params=params,
        device=torch.device("cpu"),
    )

    assert is_adv.tolist() == [True]


def test_hsja_binary_search_reports_pre_projection_distance() -> None:
    model = _MeanFlipModel()
    original = np.zeros((1, 1, 1), dtype=np.float32)
    params = {
        "clip_min": 0.0,
        "clip_max": 1.0,
        "constraint": "l2",
        "theta": 0.1,
        "shape": (1, 1, 1),
        "target_label": None,
        "zero_label": np.array([[0, 0]]),
        "clean_label": np.array([[1, 0]]),
    }

    out_image, dist, _, is_adv = _hsja_binary_search_batch(
        original_image=original,
        perturbed_images=np.ones((1, 1, 1, 1), dtype=np.float32),
        model=model,
        params=params,
        device=torch.device("cpu"),
    )

    assert is_adv.tolist() == [True]
    # 官方 HSJA：返回投影前扰动距离（dists_post_update），供下一步 delta 选择
    assert dist == pytest.approx(1.0)
    assert float(np.linalg.norm(original - out_image)) < 1.0


def test_hsja_linf_constraint_does_not_use_l2_early_stop_threshold() -> None:
    assert _hsja_should_stop_for_distance(4.99, 5.0)
    assert _hsja_should_stop_for_distance(5.0, 5.0)
    assert not _hsja_should_stop_for_distance(0.25, None)


def test_geoda_untargeted_decision_accepts_any_clean_label_change() -> None:
    attacker = _GeoDAMultiLabelAdapted(
        _MeanFlipModel(),
        device=torch.device("cpu"),
        sub_dim=1,
    )
    clean_label = np.array([[1, 0]])

    assert not attacker.is_adversarial(torch.zeros(1, 1, 1, 1), None, clean_label)
    assert attacker.is_adversarial(torch.ones(1, 1, 1, 1), None, clean_label)


def test_geoda_gradient_estimation_counts_queries_and_reports_progress() -> None:
    reports: list[tuple[int, float | None]] = []
    attacker = _GeoDAMultiLabelAdapted(
        _MeanFlipModel(),
        device=torch.device("cpu"),
        sub_dim=1,
        grad_estimator_batch_size=2,
        max_queries=10,
        progress_callback=lambda queries, distance: reports.append((queries, distance)),
    )
    attacker._load_dct_basis((1, 1))

    _, queries = attacker.black_grad_batch(
        torch.ones(1, 1, 1, 1),
        q_max=4,
        target_label=None,
        clean_label=np.array([[1, 0]]),
    )

    assert queries == 4
    assert attacker.query_count == 4
    assert reports
    assert reports[-1][0] == 4


def test_geoda_gradient_estimation_uses_soft_query_budget() -> None:
    attacker = _GeoDAMultiLabelAdapted(
        _MeanFlipModel(),
        device=torch.device("cpu"),
        sub_dim=1,
        grad_estimator_batch_size=2,
        max_queries=3,
    )
    attacker._load_dct_basis((1, 1))
    attacker.query_count = 2

    _, queries = attacker.black_grad_batch(
        torch.ones(1, 1, 1, 1),
        q_max=4,
        target_label=None,
        clean_label=np.array([[1, 0]]),
    )

    assert queries == 4
    assert attacker.query_count == 6


def test_geoda_gradient_estimation_honors_cancel_callback() -> None:
    reports: list[tuple[int, float | None]] = []

    def cancel() -> None:
        raise TaskCancelledError("任务已取消。")

    attacker = _GeoDAMultiLabelAdapted(
        _MeanFlipModel(),
        device=torch.device("cpu"),
        sub_dim=1,
        grad_estimator_batch_size=2,
        max_queries=10,
        progress_callback=lambda queries, distance: reports.append((queries, distance)),
        cancel_callback=cancel,
    )
    attacker._load_dct_basis((1, 1))

    with pytest.raises(TaskCancelledError):
        attacker.black_grad_batch(
            torch.ones(1, 1, 1, 1),
            q_max=4,
            target_label=None,
            clean_label=np.array([[1, 0]]),
        )

    assert reports
    assert reports[-1][0] == 2


def test_hsja_honors_cancel_callback() -> None:
    def cancel() -> None:
        raise TaskCancelledError("任务已取消。")

    with pytest.raises(TaskCancelledError):
        _hsja_multilabel_adapted(
            model=_MeanFlipModel(),
            sample=np.zeros((1, 1, 1), dtype=np.float32),
            device=torch.device("cpu"),
            max_queries=10,
            max_num_evals=1,
            init_num_evals=1,
            cancel_callback=cancel,
        )


def test_geoda_curve_distance_is_l2_even_when_constraint_is_linf() -> None:
    attacker = _GeoDAMultiLabelAdapted(
        _MeanFlipModel(),
        device=torch.device("cpu"),
        sub_dim=1,
        distance_metric="linf",
    )
    x1 = torch.zeros(1, 1, 1, 2)
    x2 = torch.ones(1, 1, 1, 2)

    assert attacker._compute_distance(x1, x2) == 1.0
    assert attacker._compute_l2_distance(x1, x2) == pytest.approx(2**0.5)


class _ConstantProbabilityModel(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = torch.tensor([0.8, 0.2], device=inputs.device)
        return values.repeat(inputs.shape[0], 1)


class _MeanThresholdModel(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        values = (inputs.reshape(inputs.shape[0], -1).mean(dim=1) > 0.5).to(dtype=torch.float32)
        return values[:, None]


def test_boundary_l2_threshold_enables_early_stop() -> None:
    l2, queries, _ = _boundary_attack_core(
        initial_sample=np.ones((1, 1, 1), dtype=np.float32),
        target_sample=np.zeros((1, 1, 1), dtype=np.float32),
        model=_MeanThresholdModel(),
        max_test=500,
        l2_threshold=10.0,
        best_l2=float("inf"),
        device=torch.device("cpu"),
    )

    assert l2 <= 10.0
    assert queries < 500


def test_boundary_without_l2_threshold_uses_query_budget() -> None:
    _, queries, _ = _boundary_attack_core(
        initial_sample=np.ones((1, 1, 1), dtype=np.float32),
        target_sample=np.zeros((1, 1, 1), dtype=np.float32),
        model=_MeanThresholdModel(),
        max_test=20,
        l2_threshold=None,
        best_l2=float("inf"),
        device=torch.device("cpu"),
    )

    assert queries >= 20


def test_boundary_reports_best_l2_for_query_curve() -> None:
    reports: list[tuple[int, float | None]] = []

    _boundary_attack_core(
        initial_sample=np.ones((1, 1, 1), dtype=np.float32),
        target_sample=np.zeros((1, 1, 1), dtype=np.float32),
        model=_MeanThresholdModel(),
        max_test=50,
        l2_threshold=10.0,
        best_l2=float("inf"),
        device=torch.device("cpu"),
        progress_callback=lambda queries, l2: reports.append((queries, l2)),
    )

    finite_l2_values = [l2 for _, l2 in reports if l2 is not None]
    assert finite_l2_values
    assert finite_l2_values[-1] <= 10.0


def test_boundary_honors_cancel_callback() -> None:
    def cancel() -> None:
        raise TaskCancelledError("任务已取消。")

    with pytest.raises(TaskCancelledError):
        _boundary_attack_core(
            initial_sample=np.ones((1, 1, 1), dtype=np.float32),
            target_sample=np.zeros((1, 1, 1), dtype=np.float32),
            model=_MeanThresholdModel(),
            max_test=50,
            l2_threshold=10.0,
            best_l2=float("inf"),
            device=torch.device("cpu"),
            cancel_callback=cancel,
        )


def test_additional_query_helpers_honor_cancel_callback() -> None:
    def cancel() -> None:
        raise TaskCancelledError("任务已取消。")

    with pytest.raises(TaskCancelledError):
        _simba_single(
            model=_MeanFlipModel(),
            image=torch.zeros(1, 1, 1, 1),
            target_label=None,
            clean_label=np.array([[1, 0]]),
            max_queries=2,
            epsilon=0.1,
            max_changes=1,
            seed=123,
            cancel_callback=cancel,
        )


def test_simba_reports_live_query_progress() -> None:
    reports: list[tuple[int, float | None]] = []

    _, queries = _simba_single(
        model=_MeanFlipModel(),
        image=torch.zeros(1, 1, 1, 1),
        target_label=None,
        clean_label=np.array([[1, 0]]),
        max_queries=4,
        epsilon=0.1,
        max_changes=3,
        seed=123,
        progress_callback=lambda query, distance: reports.append((query, distance)),
    )

    assert queries > 1
    assert len(reports) > 1
    assert reports[0][0] == 1
    assert reports[-1][0] == queries
    assert all(distance is not None for _, distance in reports)


def test_square_attack_reports_live_query_progress() -> None:
    reports: list[tuple[int, float | None]] = []

    _, queries = _square_attack_linf(
        model=_MeanFlipModel(),
        image=torch.zeros(1, 1, 1, 1),
        target_label=None,
        clean_label=np.array([[1, 0]]),
        epsilon=0.1,
        max_queries=4,
        p_init=0.05,
        progress_callback=lambda query, distance: reports.append((query, distance)),
    )

    assert queries > 1
    assert len(reports) > 1
    assert reports[0][0] == 1
    assert reports[-1][0] == queries
    assert all(distance is not None for _, distance in reports)


def test_zoo_attack_reports_live_query_progress() -> None:
    reports: list[tuple[int, float | None]] = []

    _, queries = _zoo_l2_attack(
        model=_MeanFlipModel(),
        image=torch.zeros(1, 1, 1, 1),
        target_label=None,
        clean_label=np.array([[1, 0]]),
        max_queries=4,
        max_iters=3,
        batch_size=1,
        query_batch_size=1,
        const=1.0,
        step_size=1.0,
        finite_diff=0.5,
        progress_callback=lambda query, distance: reports.append((query, distance)),
    )

    assert queries >= 2
    assert len(reports) >= 1
    assert reports[-1][0] == queries
    assert all(distance is not None for _, distance in reports)


def test_surfree_init_success_uses_current_sample_label() -> None:
    attacker = _SurFreeMultiLabelAdapted(
        steps=1,
        max_queries=5,
        bs_gamma=0.01,
        bs_max_iteration=1,
        theta_max=30.0,
        n_ortho=2,
        rho=0.98,
        t=1,
        quantification=True,
        final_line_search=True,
    )
    attacker.model = _ConstantProbabilityModel()
    attacker.target_label = None
    attacker.clean_label = torch.tensor([[1, 0], [0, 0]])

    sample = torch.zeros(1, 1, 1, 1)

    assert not attacker._is_success(sample, sample_indices=[0]).item()
    assert attacker._is_success(sample, sample_indices=[1]).item()


def test_qeba_stepsize_search_stops_at_query_budget() -> None:
    params = {
        "clip_min": 0.0,
        "clip_max": 1.0,
        "cur_iter": 1,
        "target_label": None,
        "zero_label": np.array([[0, 0]]),
        "clean_label": np.array([[1, 0]]),
        "query_counter": [0],
        "max_queries": 5,
    }

    epsilon, queries = _qeba_geometric_progression_for_stepsize(
        x=np.zeros((1, 1, 1), dtype=np.float32),
        update=np.ones((1, 1, 1), dtype=np.float32),
        dist=1.0,
        model=_ConstantProbabilityModel(),
        params=params,
        device=torch.device("cpu"),
    )

    # 参考实现无固定重试上限：查询预算耗尽时返回 epsilon=0 保持当前对抗点
    assert epsilon == 0.0
    assert queries == 5
    assert params["query_counter"][0] == 5
