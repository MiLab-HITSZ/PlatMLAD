import pytest


pytest.importorskip("torch")

from adv_lib.library.attacks.base import BaseAttack, GradientAttack
from adv_lib.library.attacks.fgsm import FGSMAttack
from adv_lib.library.attacks.ifgsm import IFGSMAttack
from adv_lib.library.attacks.mifgsm import MIFGSMAttack
from adv_lib.library.attacks.pgd import PGDAttack


def test_gradient_attacks_inherit_from_gradient_attack() -> None:
    assert issubclass(GradientAttack, BaseAttack)
    assert issubclass(FGSMAttack, GradientAttack)
    assert issubclass(IFGSMAttack, GradientAttack)
    assert issubclass(PGDAttack, GradientAttack)
    assert issubclass(MIFGSMAttack, GradientAttack)