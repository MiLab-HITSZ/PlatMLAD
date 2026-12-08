from pathlib import Path
import sys

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from adv_lib import AttackEngine, AttackRequest
from adv_lib.engine.reporter import ConsoleReporter
from adv_lib.library.providers.dummy_dataset_provider import DummyDatasetProvider
from adv_lib.library.providers.dummy_model_provider import DummyModelProvider


def main() -> None:
    engine = AttackEngine(
        model_provider=DummyModelProvider(),
        dataset_provider=DummyDatasetProvider(),
        reporter=ConsoleReporter(),
    )
    request = AttackRequest(
        attack_name="pgd",
        model_name="dummy",
        dataset_name="dummy",
        epsilon=8 / 255,
        step_size=2 / 255,
        max_iters=10,
        random_start=True,
        device="cpu",
    )
    result = engine.run(request)
    print(result.to_dict())


if __name__ == "__main__":
    main()
