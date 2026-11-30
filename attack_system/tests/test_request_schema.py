from adv_lib.core.exceptions import ValidationError
from adv_lib.schemas.attack_request import AttackRequest


def test_attack_request_fills_default_step_size() -> None:
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        epsilon=0.3,
        step_size=None,
        max_iters=3,
    )
    assert request.step_size == 0.3 / 3


def test_attack_request_rejects_invalid_mode() -> None:
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        attack_mode="invalid",
    )
    try:
        request.validate()
    except ValidationError:
        return
    raise AssertionError("ValidationError was not raised for an invalid attack_mode.")


def test_attack_request_rejects_invalid_clip_bounds() -> None:
    request = AttackRequest(
        attack_name="fgsm",
        model_name="dummy",
        dataset_name="dummy",
        clip_bounds=(1.0, 0.0),
    )
    try:
        request.validate()
    except ValidationError:
        return
    raise AssertionError("ValidationError was not raised for invalid clip_bounds.")
