"""Defense module imports that trigger registration side-effects."""

from __future__ import annotations

from adv_lib.library.defenses.base import BaseDefense
from adv_lib.library.defenses.ml_ncen import (  # noqa: F401
    MLADPDefense,
    MLGALDefense,
    MLGPMRDefense,
    MLNCEnDefense,
)
from adv_lib.library.defenses.registry import (
    create_defense,
    get_defense_class,
    get_defenses_metadata,
    list_defenses,
    register_defense,
)

__all__ = [
    "BaseDefense",
    "MLADPDefense",
    "MLGALDefense",
    "MLGPMRDefense",
    "MLNCEnDefense",
    "create_defense",
    "get_defense_class",
    "get_defenses_metadata",
    "list_defenses",
    "register_defense",
]
