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

    label_only = ("boundary_attack", "geoda", "hsja", "qeba", "surfree")
    score_based = ("mlae_sba", "mlae_sq", "mlae_zoo")
    for name in label_only + score_based:
        assert metadata[name]["attack_setting"] == "black_box"
        assert metadata[name]["progress_mode"] == "queries"
        assert metadata[name]["problem_type"] == "classification"
        assert "max_queries" in metadata[name]["schema"]
    for name in label_only:
        # 仅标签攻击仅支持隐藏单标签（限 VOC）与隐藏全部标签
        assert metadata[name]["supported_target_strategies"] == ["hide_single", "hide_all"]
        assert metadata[name]["target_strategy_dataset_limits"]["hide_single"] == [
            "voc2007",
            "voc2012",
        ]
    for name in score_based:
        assert "untargeted" in metadata[name]["supported_target_strategies"]
        assert "hide_single" in metadata[name]["supported_target_strategies"]
        assert "label_reduction" in metadata[name]["supported_target_strategies"]
