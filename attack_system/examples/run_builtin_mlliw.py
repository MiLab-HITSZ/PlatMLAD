from pathlib import Path
import sys

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from adv_lib import AttackEngine, AttackRequest, CatalogModelProvider, map_exception
from adv_lib.engine.reporter import ConsoleReporter
from adv_lib.library.models.smoke_assets import ensure_smoke_assets
from adv_lib.library.providers.dummy_dataset_provider import DummyDatasetProvider


def main() -> None:
    ensure_smoke_assets()
    engine = AttackEngine(
        model_provider=CatalogModelProvider(),
        dataset_provider=DummyDatasetProvider(
            batch_size=1,
            input_shape=(3, 448, 448),
            num_classes=20,
        ),
        reporter=ConsoleReporter(),
    )
    request = AttackRequest(
        attack_name="ifgsm",
        model_name="mlliw",
        dataset_name="voc2007",
        input_size=(448, 448),
        epsilon=8 / 255,
        step_size=2 / 255,
        max_iters=3,
        device="cpu",
    )

    try:
        result = engine.run(request)
    except Exception as error:  # pragma: no cover - smoke example
        print(map_exception(error))
        return

    print(result.to_dict())


if __name__ == "__main__":
    main()
