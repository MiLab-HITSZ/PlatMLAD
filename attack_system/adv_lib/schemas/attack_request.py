"""Schema describing a single attack execution request."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from adv_lib.core.constants import LINF, SUPPORTED_ATTACK_MODES, SUPPORTED_NORMS, UNTARGETED
from adv_lib.core.exceptions import ValidationError


@dataclass(slots=True)
class AttackRequest:
    """User-facing configuration for one attack run."""

    attack_name: str
    model_name: str | None = None
    dataset_name: str | None = None
    attack_mode: str = UNTARGETED
    norm: str = LINF
    epsilon: float = 0.1
    step_size: float | None = 0.01
    max_iters: int = 1
    momentum: float = 1.0
    random_start: bool = False
    device: str = "cuda"
    seed: int | None = None
    save_intermediate: bool = False
    checkpoint_path: str | None = None
    input_size: tuple[int, int] = (448, 448)
    clip_bounds: tuple[float, float] = (0.0, 1.0)
    threshold: float = 0.5
    extra_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.step_size is None:
            denominator = max(self.max_iters, 1)
            self.step_size = self.epsilon / denominator if denominator else self.epsilon
        self.input_size = tuple(self.input_size or (448, 448))
        self.clip_bounds = tuple(self.clip_bounds or (0.0, 1.0))
        if self.model_name is not None:
            cleaned_model_name = str(self.model_name).strip()
            self.model_name = cleaned_model_name or None
        if self.dataset_name is not None:
            cleaned_dataset_name = str(self.dataset_name).strip()
            self.dataset_name = cleaned_dataset_name or None
        if self.checkpoint_path is not None:
            cleaned = str(self.checkpoint_path).strip()
            self.checkpoint_path = cleaned or None

    def validate(self) -> None:
        """Validate request-level fields before the engine starts running."""

        if not self.attack_name:
            raise ValidationError("必须提供攻击算法名称 attack_name。")
        if not self.model_name:
            raise ValidationError("必须提供模型名称 model_name。")
        if not self.dataset_name:
            raise ValidationError("必须提供数据集名称 dataset_name。")
        if self.attack_mode not in SUPPORTED_ATTACK_MODES:
            raise ValidationError(
                f"不支持的 attack_mode：'{self.attack_mode}'。"
                f"可选值为 {sorted(SUPPORTED_ATTACK_MODES)}。"
            )
        if self.norm not in SUPPORTED_NORMS:
            raise ValidationError(
                f"不支持的范数类型 norm：'{self.norm}'。可选值为 {sorted(SUPPORTED_NORMS)}。"
            )
        if self.epsilon < 0:
            raise ValidationError("epsilon 必须大于或等于 0。")
        if self.step_size is None or self.step_size < 0:
            raise ValidationError("step_size 必须大于或等于 0。")
        if self.max_iters < 1:
            raise ValidationError("max_iters 必须大于或等于 1。")
        if self.momentum < 0:
            raise ValidationError("momentum 必须大于或等于 0。")
        if len(self.input_size) != 2 or any(size < 1 for size in self.input_size):
            raise ValidationError("input_size 必须恰好包含两个正整数。")
        if len(self.clip_bounds) != 2:
            raise ValidationError("clip_bounds 必须恰好包含两个值。")
        lower, upper = self.clip_bounds
        if lower >= upper:
            raise ValidationError("clip_bounds 必须满足下界小于上界。")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValidationError("threshold 必须满足 0.0 <= threshold <= 1.0。")

    def to_dict(self) -> dict[str, Any]:
        """Convert the request to a plain dictionary."""

        return asdict(self)
