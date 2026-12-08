"""Centralized exception mapping for examples and future API layers."""

from __future__ import annotations

from typing import Any

from adv_lib.core.exceptions import AttackLibraryError


def map_exception(error: Exception) -> dict[str, Any]:
    """Convert any library exception into a stable dictionary payload."""

    details = getattr(error, "details", {})
    if not isinstance(details, dict):
        details = {"raw_details": details}

    if isinstance(error, AttackLibraryError):
        error_code = error.error_code
    else:
        error_code = "internal_error"

    return {
        "error_type": type(error).__name__,
        "error_code": error_code,
        "message": str(error),
        "details": details,
    }
