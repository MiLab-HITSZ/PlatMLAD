"""Reporter abstractions for local logging and realtime telemetry."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
from collections.abc import Awaitable, Callable
from typing import Any

import torch
import torch.nn.functional as F


def encode_image_tensor(image: torch.Tensor) -> str:
    from PIL import Image

    if image.ndim == 4:
        image = image[0]
    if image.ndim == 2:
        image = image.unsqueeze(0)
    if image.size(0) == 1:
        image = image.repeat(3, 1, 1)
    image = image.detach().to(torch.float32).cpu()
    image = image.clamp(0.0, 1.0)
    image = F.interpolate(
        image.unsqueeze(0),
        size=(128, 128),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    array = (image.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
    pil_image = Image.fromarray(array)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


class BaseReporter:
    """Base reporter that records logs, metrics, and step-level summaries."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.logs: list[str] = []
        self.metrics: dict[str, Any] = {}
        self.step_records: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []

    def log(self, message: str) -> None:
        self.logs.append(message)

    def log_metric(self, name: str, value: Any, *, step: int | None = None) -> None:
        payload = {"name": name, "value": value}
        if step is not None:
            payload["step"] = step
        self.metrics[name] = value
        self.step_records.append({"metric": payload})

    def set_metric(self, name: str, value: Any) -> None:
        self.log_metric(name, value)

    def log_image(self, *, name: str, image: torch.Tensor, step: int | None = None) -> None:
        record: dict[str, Any] = {"name": name, "image": image.detach().cpu()}
        if step is not None:
            record["step"] = step
        self.images.append(record)

    def report_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        perturbation: float | None = None,
        success_rate: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {"step": step}
        if loss is not None:
            record["loss"] = loss
            self.log_metric("loss", loss, step=step)
        if perturbation is not None:
            record["perturbation"] = perturbation
            self.log_metric("perturbation", perturbation, step=step)
        if success_rate is not None:
            record["success_rate"] = success_rate
            self.log_metric("success_rate", success_rate, step=step)
        if extra:
            record.update(extra)
        self.step_records.append(record)


class MemoryReporter(BaseReporter):
    """In-memory reporter used by default in tests and engine runs."""


class CallbackReporter(BaseReporter):
    """Reporter that records locally and forwards events to lightweight callbacks."""

    def __init__(
        self,
        *,
        on_log: Callable[[str], None] | None = None,
        on_metric: Callable[[str, Any, int | None], None] | None = None,
        on_step: Callable[[int, float | None, float | None, float | None, dict[str, Any] | None], None] | None = None,
        on_image: Callable[[str, torch.Tensor, int | None], None] | None = None,
    ) -> None:
        self._on_log = on_log
        self._on_metric = on_metric
        self._on_step = on_step
        self._on_image = on_image
        super().__init__()

    def log(self, message: str) -> None:
        super().log(message)
        if self._on_log is not None:
            self._on_log(message)

    def log_metric(self, name: str, value: Any, *, step: int | None = None) -> None:
        super().log_metric(name, value, step=step)
        if self._on_metric is not None:
            self._on_metric(name, value, step)

    def report_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        perturbation: float | None = None,
        success_rate: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().report_step(
            step=step,
            loss=loss,
            perturbation=perturbation,
            success_rate=success_rate,
            extra=extra,
        )
        if self._on_step is not None:
            self._on_step(step, loss, perturbation, success_rate, extra)

    def log_image(self, *, name: str, image: torch.Tensor, step: int | None = None) -> None:
        super().log_image(name=name, image=image, step=step)
        if self._on_image is not None:
            self._on_image(name, image, step)


class ConsoleReporter(BaseReporter):
    """Reporter that mirrors key events to stdout while keeping local records."""

    def log(self, message: str) -> None:
        super().log(message)
        print(message)

    def report_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        perturbation: float | None = None,
        success_rate: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().report_step(
            step=step,
            loss=loss,
            perturbation=perturbation,
            success_rate=success_rate,
            extra=extra,
        )
        fields: list[str] = [f"step={step}"]
        if loss is not None:
            fields.append(f"loss={loss:.6f}")
        if perturbation is not None:
            fields.append(f"perturbation={perturbation:.6f}")
        if success_rate is not None:
            fields.append(f"success_rate={success_rate:.4f}")
        print(" | ".join(fields))


class CompositeReporter(BaseReporter):
    """Fan-out reporter that forwards events to multiple reporters."""

    def __init__(self, *reporters: BaseReporter) -> None:
        self._reporters = [reporter for reporter in reporters if reporter is not None]
        super().__init__()

    def reset(self) -> None:
        super().reset()
        for reporter in getattr(self, "_reporters", []):
            reporter.reset()

    def log(self, message: str) -> None:
        super().log(message)
        for reporter in self._reporters:
            reporter.log(message)

    def log_metric(self, name: str, value: Any, *, step: int | None = None) -> None:
        super().log_metric(name, value, step=step)
        for reporter in self._reporters:
            reporter.log_metric(name, value, step=step)

    def log_image(self, *, name: str, image: torch.Tensor, step: int | None = None) -> None:
        super().log_image(name=name, image=image, step=step)
        for reporter in self._reporters:
            reporter.log_image(name=name, image=image, step=step)

    def report_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        perturbation: float | None = None,
        success_rate: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().report_step(
            step=step,
            loss=loss,
            perturbation=perturbation,
            success_rate=success_rate,
            extra=extra,
        )
        for reporter in self._reporters:
            reporter.report_step(
                step=step,
                loss=loss,
                perturbation=perturbation,
                success_rate=success_rate,
                extra=extra,
            )


class WebSocketReporter(BaseReporter):
    """Realtime reporter that pushes metrics/images through WebSocket events."""

    def __init__(
        self,
        *,
        task_id: str,
        sender: Callable[[str, dict[str, Any]], Awaitable[None]],
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.task_id = task_id
        self.sender = sender
        self.loop = loop
        self._owner_thread_id = threading.get_ident()
        super().__init__()

    def log(self, message: str) -> None:
        super().log(message)
        self._emit({"type": "log", "message": message})

    def log_metric(self, name: str, value: Any, *, step: int | None = None) -> None:
        super().log_metric(name, value, step=step)
        payload: dict[str, Any] = {"type": "metric", "name": name, "value": value}
        if step is not None:
            payload["step"] = step
        self._emit(payload)

    def report_step(
        self,
        *,
        step: int,
        loss: float | None = None,
        perturbation: float | None = None,
        success_rate: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().report_step(
            step=step,
            loss=loss,
            perturbation=perturbation,
            success_rate=success_rate,
            extra=extra,
        )
        payload: dict[str, Any] = {"type": "step", "step": step}
        if loss is not None:
            payload["loss"] = loss
        if perturbation is not None:
            payload["perturbation"] = perturbation
        if success_rate is not None:
            payload["success_rate"] = success_rate
        if extra:
            payload["extra"] = extra
            progress = extra.get("progress")
            if isinstance(progress, dict):
                payload["progress"] = progress
        self._emit(payload)

    def log_image(self, *, name: str, image: torch.Tensor, step: int | None = None) -> None:
        super().log_image(name=name, image=image, step=step)
        encoded = self._encode_image(image)
        payload: dict[str, Any] = {
            "type": "image",
            "name": name,
            "image_base64": encoded,
        }
        if step is not None:
            payload["step"] = step
        self._emit(payload)

    def _emit(self, payload: dict[str, Any]) -> None:
        payload["task_id"] = self.task_id
        coroutine = self.sender(self.task_id, payload)
        if self.loop is None:
            try:
                asyncio.run(coroutine)
            except RuntimeError:
                pass
            return
        if self.loop.is_running():
            if threading.get_ident() == self._owner_thread_id:
                self.loop.create_task(coroutine)
            else:
                asyncio.run_coroutine_threadsafe(coroutine, self.loop)
            return
        try:
            self.loop.run_until_complete(coroutine)
        except RuntimeError:
            pass

    @staticmethod
    def _encode_image(image: torch.Tensor) -> str:
        return encode_image_tensor(image)

