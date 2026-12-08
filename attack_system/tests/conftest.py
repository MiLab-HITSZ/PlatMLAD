from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import pytest

_TEST_ARTIFACT_ROOT = Path(__file__).resolve().parents[1] / "test_artifacts" / "tmp"


def _slugify_nodeid(nodeid: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid).strip("._")
    digest = hashlib.sha1(nodeid.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:80]}_{digest}" if slug else digest


def _prepare_case_dir(nodeid: str) -> Path:
    _TEST_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    base_name = _slugify_nodeid(nodeid)
    candidate = _TEST_ARTIFACT_ROOT / base_name

    if candidate.exists():
        shutil.rmtree(candidate, ignore_errors=True)
    if candidate.exists():
        suffix = 1
        while True:
            fallback = _TEST_ARTIFACT_ROOT / f"{base_name}_{suffix}"
            if not fallback.exists():
                candidate = fallback
                break
            suffix += 1

    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Use a repo-local temp directory to avoid host temp permission issues."""

    return _prepare_case_dir(request.node.nodeid)
