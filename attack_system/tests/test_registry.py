import pytest


torch = pytest.importorskip("torch")

from adv_lib.library.attacks.registry import ATTACK_REGISTRY, list_attacks


def test_expected_attacks_are_registered() -> None:
    expected = {
        "fgsm",
        "ifgsm",
        "pgd",
        "mifgsm",
        "ml_cw",
        "ml_deepfool",
        "ml_jsma",
        "ml_rank1",
        "ml_rank2",
        "boundary_attack",
        "geoda",
        "hsja",
        "mlae_sba",
        "mlae_sq",
        "mlae_zoo",
        "qeba",
        "surfree",
    }
    assert expected.issubset(set(list_attacks()))
    assert expected.issubset(set(ATTACK_REGISTRY.keys()))


def test_black_box_attacks_expose_metadata() -> None:
    from adv_lib.library.attacks.registry import get_attacks_metadata

    metadata = {item["value"]: item for item in get_attacks_metadata()}

    for name in ("boundary_attack", "geoda", "hsja", "mlae_sba", "mlae_sq", "mlae_zoo", "qeba", "surfree"):
        assert metadata[name]["attack_setting"] == "black_box"
        assert metadata[name]["progress_mode"] == "queries"
        assert metadata[name]["problem_type"] == "classification"
        assert "untargeted" in metadata[name]["supported_target_strategies"]
        assert "max_queries" in metadata[name]["schema"]
