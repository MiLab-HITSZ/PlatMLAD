"""Shared helpers for optional resource catalog files."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RESOURCE_CATALOG_ENV = "ATTACK_SYSTEM_RESOURCE_CATALOG"


@dataclass(frozen=True, slots=True)
class ResourceCatalog:
    """Loaded resource catalog and its filesystem base directory."""

    path: Path
    data: dict[str, Any]

    @property
    def base_dir(self) -> Path:
        return self.path.parent


def load_resource_catalog(catalog_path: Path | str | None = None) -> ResourceCatalog | None:
    """Load the optional JSON resource catalog."""

    raw_path = catalog_path or os.environ.get(RESOURCE_CATALOG_ENV)
    if not raw_path:
        return None

    path = resolve_catalog_path(raw_path, base_dir=Path.cwd())
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Resource catalog root must be a JSON object.")
    return ResourceCatalog(path=path, data=data)


def resolve_catalog_path(raw_path: Path | str, *, base_dir: Path) -> Path:
    """Resolve a catalog path after expanding env vars and user home."""

    expanded = os.path.expandvars(str(raw_path))
    path = Path(expanded).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def format_path_template(template: str, **values: object) -> str:
    """Format a path template with runtime values such as split."""

    return template.format(**values)
