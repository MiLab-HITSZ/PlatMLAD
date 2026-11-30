"""Custom exceptions for the attack library."""


from __future__ import annotations

from typing import Any


class AttackLibraryError(Exception):
    """Base error for all library-specific failures."""

    error_code = "attack_library_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class RegistryError(AttackLibraryError):
    """Raised when registry operations fail."""

    error_code = "registry_error"


class ValidationError(AttackLibraryError):
    """Raised when request or parameter validation fails."""

    error_code = "validation_error"


class ProviderError(AttackLibraryError):
    """Raised when a provider cannot supply the requested resource."""

    error_code = "provider_error"


class ModelConfigError(AttackLibraryError):
    """Raised when a model and dataset combination cannot be resolved."""

    error_code = "model_config_error"


class ModelAssetNotFoundError(AttackLibraryError):
    """Raised when a required checkpoint or asset file is missing."""

    error_code = "model_asset_not_found"


class ModelLoadError(AttackLibraryError):
    """Raised when a model asset exists but cannot be loaded."""

    error_code = "model_load_error"


class UnsupportedModelError(AttackLibraryError):
    """Raised when the requested model name is not supported."""

    error_code = "unsupported_model"


class DatasetConfigError(AttackLibraryError):
    """Raised when dataset config resolution fails."""

    error_code = "dataset_config_error"


class DatasetAssetNotFoundError(AttackLibraryError):
    """Raised when required dataset assets are missing."""

    error_code = "dataset_asset_not_found"


class TaskCancelledError(AttackLibraryError):
    """Raised when a running attack task is cancelled by the user."""

    error_code = "task_cancelled"
