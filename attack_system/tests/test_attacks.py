import pytest


torch = pytest.importorskip("torch")

from adv_lib import AttackEngine, AttackRequest
from adv_lib.library.providers.dummy_dataset_provider import DummyDatasetProvider
from adv_lib.library.providers.dummy_model_provider import DummyModelProvider


@pytest.mark.parametrize(
    ("attack_name", "max_iters", "random_start"),
    [
        ("fgsm", 1, False),
        ("ifgsm", 4, False),
        ("pgd", 4, True),
        ("mifgsm", 4, False),
    ],
)
def test_attacks_respect_linf_budget(
    attack_name: str,
    max_iters: int,
    random_start: bool,
) -> None:
    epsilon = 8 / 255
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
    )
    request = AttackRequest(
        attack_name=attack_name,
        model_name="dummy",
        dataset_name="dummy",
        epsilon=epsilon,
        step_size=2 / 255,
        max_iters=max_iters,
        random_start=random_start,
    )

    result = engine.run(request)
    max_linf = max(result.perturbation_norms["linf"])

    assert max_linf <= epsilon + 1e-6
    assert len(result.losses) == max_iters
