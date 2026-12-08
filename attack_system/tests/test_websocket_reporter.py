from __future__ import annotations

import base64

import pytest

torch = pytest.importorskip("torch")

from adv_lib.engine.reporter import WebSocketReporter


def test_websocket_reporter_emits_step_and_image_events() -> None:
    events: list[tuple[str, dict[str, object]]] = []

    async def sender(task_id: str, payload: dict[str, object]) -> None:
        events.append((task_id, payload))

    reporter = WebSocketReporter(task_id="task-1", sender=sender)
    reporter.report_step(step=1, loss=0.5, perturbation=0.1, success_rate=0.0)
    reporter.log_image(name="adv", image=torch.rand(1, 3, 16, 16), step=1)

    event_types = [payload["type"] for _, payload in events]
    assert "step" in event_types
    assert "image" in event_types

    image_payload = next(payload for _, payload in events if payload["type"] == "image")
    assert image_payload["task_id"] == "task-1"
    assert image_payload["name"] == "adv"
    encoded = image_payload["image_base64"]
    assert isinstance(encoded, str)
    assert len(base64.b64decode(encoded)) > 0

