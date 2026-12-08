from __future__ import annotations

import importlib
import io
import time
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import api


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _reset_task_store() -> None:
    api.TASK_STORE.clear()
    api.TASK_CANCEL_EVENTS.clear()


def test_default_upload_root_is_project_local(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.delenv("ATTACK_SYSTEM_UPLOAD_ROOT", raising=False)

        reloaded_api = importlib.reload(api)

        assert reloaded_api.UPLOAD_ROOT == PROJECT_ROOT / "uploaded_checkpoints"
    importlib.reload(api)


def test_upload_root_respects_environment_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_root = tmp_path / "server_uploads"
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.setenv("ATTACK_SYSTEM_UPLOAD_ROOT", str(upload_root))

        reloaded_api = importlib.reload(api)

        assert reloaded_api.UPLOAD_ROOT == upload_root
    importlib.reload(api)


def test_get_config_returns_expected_sections() -> None:
    client = TestClient(api.app)
    response = client.get("/api/config")
    assert response.status_code == 200
    payload = response.json()
    assert "attacks" in payload
    assert "models" in payload
    assert "datasets" in payload
    assert isinstance(payload["attacks"], list)
    assert payload["attacks"]
    assert isinstance(payload["attacks"][0], dict)
    assert "value" in payload["attacks"][0]
    assert "schema" in payload["attacks"][0]
    assert "problem_type" in payload["attacks"][0]
    assert "supported_target_strategies" in payload["attacks"][0]


def test_create_attack_task_uses_background_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_runner(task_id: str, payload: dict[str, object]) -> None:
        api.TASK_STORE[task_id]["status"] = "succeeded"
        api.TASK_STORE[task_id]["updated_at"] = time.time()
        api.TASK_STORE[task_id]["result"] = {
            "success_rate": 1.0,
            "successful_image_count": 1,
            "processed_image_count": 1,
            "request": payload,
        }

    monkeypatch.setattr(api, "_run_attack_task", fake_runner)
    client = TestClient(api.app)

    response = client.post(
        "/api/attack",
        json={
            "attack_name": "fgsm",
            "model_name": "mlgcn",
            "dataset_name": "voc2007",
            "epsilon": 0.03,
            "step_size": 0.01,
            "max_iters": 1,
            "batch_size": 1,
        },
    )
    assert response.status_code == 200
    task_id = response.json()["task_id"]

    status_response = client.get(f"/api/tasks/{task_id}")
    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["status"] == "succeeded"
    assert status_payload["result"]["success_rate"] == 1.0
    assert status_payload["result"]["successful_image_count"] == 1
    assert status_payload["request"]["sample_count"] == 200


def test_create_attack_task_accepts_target_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_runner(task_id: str, payload: dict[str, object]) -> None:
        api.TASK_STORE[task_id]["status"] = "succeeded"
        api.TASK_STORE[task_id]["updated_at"] = time.time()
        api.TASK_STORE[task_id]["result"] = {"success_rate": 1.0, "request": payload}

    monkeypatch.setattr(api, "_run_attack_task", fake_runner)
    client = TestClient(api.app)

    response = client.post(
        "/api/attack",
        json={
            "attack_name": "fgsm",
            "model_name": "mlgcn",
            "dataset_name": "voc2012",
            "attack_mode": "targeted",
            "target_strategy": "hide_all",
            "epsilon": 0.03,
            "step_size": 0.01,
            "max_iters": 1,
            "batch_size": 1,
        },
    )
    assert response.status_code == 200
    task_id = response.json()["task_id"]

    status_response = client.get(f"/api/tasks/{task_id}")
    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload["result"]["request"]["attack_mode"] == "targeted"
    assert status_payload["result"]["request"]["target_strategy"] == "hide_all"


def test_create_black_box_task_uses_query_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_runner(task_id: str, payload: dict[str, object]) -> None:
        del task_id, payload

    monkeypatch.setattr(api, "_run_attack_task", fake_runner)
    client = TestClient(api.app)

    response = client.post(
        "/api/attack",
        json={
            "attack_name": "boundary_attack",
            "model_name": "mlgcn",
            "dataset_name": "voc2007",
            "norm": "L2",
            "max_queries": 123,
            "batch_size": 1,
            "sample_count": 1,
        },
    )

    assert response.status_code == 200
    progress = response.json()["progress"]
    assert progress["mode"] == "queries"
    assert progress["current_query"] == 0
    assert progress["total_queries"] == 123


def test_metric_event_updates_perturbation_summary_in_task_store() -> None:
    task = {}

    api._apply_event_state_to_task(
        task,
        {"type": "metric", "name": "linf_mean", "value": 0.123},
    )
    api._apply_event_state_to_task(
        task,
        {"type": "metric", "name": "queries_mean", "value": 12.5},
    )

    assert task["perturbation_summary"]["linf_mean"] == 0.123
    assert task["perturbation_summary"]["queries_mean"] == 12.5


def test_upload_checkpoint_accepts_supported_suffix() -> None:
    client = TestClient(api.app)
    response = client.post(
        "/api/upload-checkpoint",
        files={"file": ("demo_model.pth", io.BytesIO(b"checkpoint"), "application/octet-stream")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["file_name"] == "demo_model.pth"
    assert payload["checkpoint_path"].endswith(".pth")


def test_upload_checkpoint_rejects_unsupported_suffix() -> None:
    client = TestClient(api.app)
    response = client.post(
        "/api/upload-checkpoint",
        files={"file": ("bad_model.txt", io.BytesIO(b"not-a-checkpoint"), "text/plain")},
    )
    assert response.status_code == 400


def test_cancel_running_task_sets_cancelling_status() -> None:
    task_id = "running-task"
    api.TASK_CANCEL_EVENTS[task_id] = api.threading.Event()
    api.TASK_STORE[task_id] = {
        "task_id": task_id,
        "status": "running",
        "request": {"attack_name": "pgd", "max_iters": 10, "batch_size": 8},
        "progress": {
            "current_step": 2,
            "total_steps": 10,
            "batch_size": 8,
            "parallel_image_count": 8,
            "progress_percent": 20.0,
            "mode": "batch_parallel",
        },
        "result": None,
        "error": None,
        "events": [],
    }
    client = TestClient(api.app)

    response = client.post(f"/api/tasks/{task_id}/cancel")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "cancelling"
    assert api.TASK_CANCEL_EVENTS[task_id].is_set()


def test_cancel_queued_task_sets_cancelled_status() -> None:
    task_id = "queued-task"
    api.TASK_CANCEL_EVENTS[task_id] = api.threading.Event()
    api.TASK_STORE[task_id] = {
        "task_id": task_id,
        "status": "queued",
        "request": {"attack_name": "fgsm", "max_iters": 1, "batch_size": 4},
        "progress": {
            "current_step": 0,
            "total_steps": 1,
            "batch_size": 4,
            "parallel_image_count": 4,
            "progress_percent": 0.0,
            "mode": "batch_parallel",
        },
        "result": None,
        "error": None,
        "events": [],
    }
    client = TestClient(api.app)

    response = client.post(f"/api/tasks/{task_id}/cancel")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "cancelled"
