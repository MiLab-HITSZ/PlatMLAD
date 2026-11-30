"""Shared constants used by the first-stage attack library."""

UNTARGETED = "untargeted"
TARGETED = "targeted"

TARGET_STRATEGY_HIDE_ALL = "hide_all"
TARGET_STRATEGY_SHOW_ALL = "show_all"
TARGET_STRATEGY_SINGLE_HIDE_RANDOM = "single_hide_random"
TARGET_STRATEGY_SINGLE_ADD_RANDOM = "single_add_random"

LINF = "L_inf"
L2 = "L2"
L0 = "L0"

GRADIENT = "gradient"
OPTIMIZATION = "optimization"
BLACK_BOX = "black_box"
TRANSFER = "transfer"

WHITE_BOX = "white_box"
SEMI_BLACK_BOX = "semi_black_box"
BLACK_BOX_SETTING = "black_box"

SUPPORTED_ATTACK_MODES = {UNTARGETED, TARGETED}
SUPPORTED_TARGET_STRATEGIES = {
    TARGET_STRATEGY_HIDE_ALL,
    TARGET_STRATEGY_SHOW_ALL,
    TARGET_STRATEGY_SINGLE_HIDE_RANDOM,
    TARGET_STRATEGY_SINGLE_ADD_RANDOM,
}
SUPPORTED_NORMS = {LINF, L2, L0}
