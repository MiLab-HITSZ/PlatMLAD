"""FastAPI entrypoint for lightweight attack task orchestration."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import shutil
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
import torch

from adv_lib import AttackEngine, AttackRequest, CatalogDatasetProvider, CatalogModelProvider, map_exception
from adv_lib.core.exceptions import TaskCancelledError
from adv_lib.engine.defense_engine import DefenseEngine
from adv_lib.engine.reporter import CompositeReporter, MemoryReporter, WebSocketReporter
from adv_lib.library.attacks.registry import get_attacks_metadata
from adv_lib.library.datasets.config import SUPPORTED_DATASET_NAMES
from adv_lib.library.defenses.registry import get_defenses_metadata
from adv_lib.library.models.config import SUPPORTED_MODEL_NAMES

APP_ROOT = Path(__file__).resolve().parent
WEB_ROOT = APP_ROOT / "web"
UPLOAD_ROOT = Path(
    os.environ.get("ATTACK_SYSTEM_UPLOAD_ROOT")
    or APP_ROOT / "uploaded_checkpoints"
).expanduser()

LOGGER = logging.getLogger(__name__)

APP_EVENT_LOOP: asyncio.AbstractEventLoop | None = None
TASK_STORE: dict[str, dict[str, Any]] = {}
TASK_WS_CONNECTIONS: dict[str, set[WebSocket]] = {}
TASK_CANCEL_EVENTS: dict[str, threading.Event] = {}
TASK_STORE_LOCK = threading.Lock()
ALLOWED_CHECKPOINT_SUFFIXES = (".pth", ".pth.tar")
SUMMARY_METRIC_NAMES = {
    "linf_mean",
    "l2_mean",
    "l1_mean",
    "l0_mean",
    "rmsd_mean",
    "queries_mean",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    del app
    global APP_EVENT_LOOP
    APP_EVENT_LOOP = asyncio.get_running_loop()
    try:
        yield
    finally:
        APP_EVENT_LOOP = None
        TASK_WS_CONNECTIONS.clear()
        TASK_CANCEL_EVENTS.clear()


app = FastAPI(title="多标签对抗鲁棒性测评平台", version="0.5.0", lifespan=lifespan)
app.mount("/web", StaticFiles(directory=WEB_ROOT), name="web")


class AttackTaskPayload(BaseModel):
    """Incoming task payload used by `POST /api/attack`."""

    attack_name: str
    model_name: str
    dataset_name: str = "voc2012"
    attack_mode: str = "untargeted"
    target_strategy: str | None = None
    target_label_index: int | None = Field(default=None, ge=0)
    norm: str = "L_inf"
    epsilon: float = 0.1
    step_size: float = 0.01
    max_iters: int = 10
    momentum: float = 1.0
    random_start: bool = False
    device: str = "cuda"
    seed: int | None = None
    sample_count: int | None = Field(default=200, ge=1)
    checkpoint_path: str | None = None
    input_size: tuple[int, int] = (448, 448)
    clip_bounds: tuple[float, float] = (0.0, 1.0)
    threshold: float = 0.5
    batch_size: int = Field(default=1, ge=1, le=64)
    dataset_split: str | None = None
    save_intermediate: bool = True
    # ML-CW specific parameters
    binary_search_steps: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=0.01, gt=0)
    initial_const: float = Field(default=1e5, gt=0)
    confidence: float = Field(default=0.0, ge=0)
    # ML-JSMA specific parameters
    theta: float = Field(default=1.0, gt=0)
    gamma: int = Field(default=10, ge=1)
    # Decision-based black-box attack parameters
    max_queries: int = Field(default=3000, ge=1)
    init_attempts: int = Field(default=100, ge=1)
    tol: float = Field(default=0.01, ge=0)
    l2_threshold: float | None = Field(default=None, ge=0)
    max_l2_success: float | None = Field(default=None, gt=0)
    success_norm: str | None = None
    success_norm_threshold: float | None = Field(default=None, gt=0)
    early_stop_threshold: float | None = Field(default=None, ge=0)
    init_num_evals: int = Field(default=100, ge=1)
    max_num_evals: int = Field(default=10000, ge=1)
    search_gamma: float | None = Field(default=None, ge=0)
    sub_dim: int = Field(default=75, ge=1)
    grad_estimator_batch_size: int = Field(default=40, ge=1)
    sigma: float = Field(default=0.0002, ge=0)
    mu: float = Field(default=0.6, ge=0)
    p_init: float = Field(default=0.05, ge=0)
    max_changes: int | None = Field(default=None, ge=1)
    simba_seed: int = Field(default=123, ge=0)
    zoo_finite_diff: float = Field(default=0.5, ge=0)
    zoo_query_batch_size: int = Field(default=8, ge=1)
    low_dim_size: int | None = Field(default=None, ge=1)
    spatial_factor: float | None = Field(default=None, gt=0)
    lp_threshold_step: float | None = Field(default=None, ge=0)
    lp_min_threshold: float | None = Field(default=None, ge=0)
    lp_stall_iters: int | None = Field(default=None, ge=1)
    lp_time_limit: float | None = Field(default=None, ge=0)
    lp_box_bound: float | None = Field(default=None, gt=0)
    init_max_queries: int | None = Field(default=None, ge=1)
    surfree_bs_gamma: float = Field(default=0.01, ge=0)
    surfree_bs_max_iteration: int = Field(default=10, ge=1)
    surfree_theta_max: float = Field(default=30.0, ge=0)
    surfree_n_ortho: int = Field(default=100, ge=1)
    surfree_rho: float = Field(default=0.98, ge=0, le=1)
    surfree_t: int = Field(default=1, ge=1)

class DefenseTaskPayload(BaseModel):
    """Incoming task payload used by `POST /api/defense`."""

    defense_name: str = "ml_ncen"
    model_name: str
    dataset_name: str = "voc2012"
    device: str = "cuda"
    seed: int | None = None
    checkpoint_path: str | None = None
    epochs: int = Field(default=100, ge=1)
    batch_size: int = Field(default=16, ge=1)
    lr: float = Field(default=0.01, gt=0)
    lrp: float = Field(default=0.1, ge=0)
    momentum: float = Field(default=0.9, ge=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    model_num: int = Field(default=3, ge=2)
    para_norm: float = Field(default=0.06, ge=0)
    para_cos: float = Field(default=0.06, ge=0)
    div_weight: float = Field(default=0.1, ge=0)
    eq_weight: float = Field(default=10.0, ge=0)
    proj_weight: float = Field(default=0.5, ge=0)
    entropy_weight: float = Field(default=2.0, ge=0)
    det_weight: float = Field(default=0.5, ge=0)
    epoch_step: list[int] = Field(default_factory=lambda: [40])
    save_path: str = Field(..., min_length=1)
    image_size: int = Field(default=448, ge=1)
    eval_attack_name: str | None = None
    eval_sample_count: int = Field(default=100, ge=1)
    eval_target_strategy: str = "hide_all"
    eval_epsilon: float | None = Field(default=None, gt=0)
    eval_max_iters: int | None = Field(default=None, ge=1)
    eval_max_queries: int | None = Field(default=None, ge=1)
    workers: int = Field(default=0, ge=0)

    @field_validator("save_path")
    @classmethod
    def _save_path_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("save_path must not be blank.")
        return value


class DefenseRequest:
    """Lightweight request object consumed by DefenseEngine."""

    def __init__(
        self,
        *,
        defense_name: str,
        model_name: str,
        dataset_name: str,
        device: str,
        seed: int | None,
        checkpoint_path: str | None,
        extra_params: dict[str, Any],
    ) -> None:
        self.defense_name = defense_name
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.device = device
        self.seed = seed
        self.checkpoint_path = checkpoint_path
        self.extra_params = extra_params


def _build_defense_progress(*, epoch: int, total_epochs: int, mAP: float) -> dict[str, Any]:
    safe_total = max(int(total_epochs), 1)
    safe_epoch = min(max(int(epoch), 0), safe_total)
    return {
        "current_batch": safe_epoch,
        "total_batches": safe_total,
        "current_step": safe_epoch,
        "total_steps": safe_total,
        "batch_size": 1,
        "parallel_image_count": 1,
        "completed_images": safe_epoch,
        "target_image_count": safe_total,
        "progress_percent": round((safe_epoch / safe_total) * 100.0, 2),
        "mode": "epochs",
        "val_mAP": round(mAP, 3),
    }


def _set_task(task_id: str, payload: dict[str, Any]) -> None:
    with TASK_STORE_LOCK:
        TASK_STORE[task_id] = payload


def _patch_task(task_id: str, patch: dict[str, Any]) -> None:
    with TASK_STORE_LOCK:
        task = TASK_STORE.get(task_id)
        if task is None:
            return
        task.update(patch)


def _get_task(task_id: str) -> dict[str, Any] | None:
    with TASK_STORE_LOCK:
        task = TASK_STORE.get(task_id)
        if task is None:
            return None
        copied = dict(task)
        if "events" in copied:
            copied["events"] = list(copied["events"])
        if "batch_previews" in copied:
            copied["batch_previews"] = list(copied["batch_previews"])
        return copied


async def _broadcast_task_event(task_id: str, payload: dict[str, Any]) -> None:
    with TASK_STORE_LOCK:
        task = TASK_STORE.get(task_id)
        if task is not None:
            if _should_drop_realtime_payload(task, payload):
                return
            _apply_event_state_to_task(task, payload)
            events = task.setdefault("events", [])
            events.append(payload)
            if len(events) > 300:
                del events[:-300]
        sockets = list(TASK_WS_CONNECTIONS.get(task_id, set()))

    dead_sockets: list[WebSocket] = []
    for socket in sockets:
        try:
            await socket.send_json(payload)
        except Exception:
            dead_sockets.append(socket)

    if dead_sockets:
        with TASK_STORE_LOCK:
            live = TASK_WS_CONNECTIONS.get(task_id)
            if live is not None:
                for socket in dead_sockets:
                    live.discard(socket)


def _should_drop_realtime_payload(task: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Discard stale high-volume events once cancellation or a terminal state wins."""

    if payload.get("type") == "status":
        return False
    status = str(task.get("status", ""))
    if bool(task.get("cancel_requested")) or status in {"cancelling", "cancelled", "failed", "succeeded"}:
        return payload.get("type") in {"step", "metric", "image", "log"}
    return False


def _emit_task_event(task_id: str, payload: dict[str, Any]) -> None:
    if APP_EVENT_LOOP is None:
        return
    if APP_EVENT_LOOP.is_running():
        asyncio.run_coroutine_threadsafe(
            _broadcast_task_event(task_id, payload),
            APP_EVENT_LOOP,
        )


def _build_error_payload(error: Exception) -> dict[str, Any]:
    mapped_error = map_exception(error)
    payload = dict(mapped_error)
    payload["traceback"] = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    cause = error.__cause__ or error.__context__
    if cause is not None:
        payload["cause"] = {
            "error_type": type(cause).__name__,
            "message": str(cause),
        }
        cause_details = getattr(cause, "details", None)
        if cause_details is not None:
            payload["cause"]["details"] = cause_details
    return payload


def _resolve_total_steps(
    attack_name: str,
    max_iters: int,
    binary_search_steps: int = 10,
    gamma: int = 10,
) -> int:
    normalized = str(attack_name).lower()
    if normalized == "fgsm":
        return 1
    if normalized in {"ml_cw", "ml_rank1", "ml_rank2"}:
        return max(int(binary_search_steps), 1)
    if normalized == "ml_jsma":
        return max(int(gamma), 1)
    return max(int(max_iters), 1)


def _build_progress_payload(
    *,
    batch_index: int,
    total_batches: int,
    current_step: int,
    total_steps: int,
    batch_size: int,
    completed_images: int = 0,
    target_image_count: int = 0,
) -> dict[str, Any]:
    safe_total_batches = max(int(total_batches), 1)
    safe_total = max(int(total_steps), 1)
    safe_step = min(max(int(current_step), 0), safe_total)
    safe_batch_index = min(max(int(batch_index), 1), safe_total_batches)
    safe_batch_size = max(int(batch_size), 1)
    safe_target = max(int(target_image_count), 1)
    images_done = max(int(completed_images), 0) + safe_batch_size * (safe_step / safe_total)
    ratio = min(images_done / safe_target, 1.0)
    return {
        "current_batch": safe_batch_index,
        "total_batches": safe_total_batches,
        "current_step": safe_step,
        "total_steps": safe_total,
        "batch_size": safe_batch_size,
        "parallel_image_count": safe_batch_size,
        "completed_images": max(int(completed_images), 0),
        "target_image_count": max(int(target_image_count), 0),
        "progress_percent": round(ratio * 100.0, 2),
        "mode": "dataset_batches",
    }


def _build_query_progress_payload(
    *,
    batch_index: int,
    total_batches: int,
    current_queries: int,
    total_queries: int,
    batch_size: int,
    completed_images: int = 0,
    target_image_count: int = 0,
) -> dict[str, Any]:
    safe_total_batches = max(int(total_batches), 1)
    safe_total = max(int(total_queries), 1)
    safe_queries = min(max(int(current_queries), 0), safe_total)
    safe_batch_index = min(max(int(batch_index), 1), safe_total_batches)
    safe_batch_size = max(int(batch_size), 1)
    safe_target = max(int(target_image_count), 1)
    images_done = max(int(completed_images), 0) + safe_batch_size * (safe_queries / safe_total)
    ratio = min(images_done / safe_target, 1.0)
    return {
        "current_batch": safe_batch_index,
        "total_batches": safe_total_batches,
        "current_step": safe_queries,
        "total_steps": safe_total,
        "current_query": safe_queries,
        "total_queries": safe_total,
        "batch_size": safe_batch_size,
        "parallel_image_count": safe_batch_size,
        "completed_images": max(int(completed_images), 0),
        "target_image_count": max(int(target_image_count), 0),
        "progress_percent": round(ratio * 100.0, 2),
        "mode": "queries",
    }


def _uses_query_progress(attack_name: str) -> bool:
    normalized = str(attack_name).lower()
    return any(
        item.get("value") == normalized and item.get("progress_mode") == "queries"
        for item in get_attacks_metadata()
    )


def _build_initial_progress_from_payload(request_payload: dict[str, Any]) -> dict[str, Any]:
    sample_count = request_payload.get("sample_count")
    batch_size = int(request_payload.get("batch_size", 1))
    target_image_count = int(sample_count) if sample_count not in (None, "") else batch_size
    total_batches = max((target_image_count + batch_size - 1) // batch_size, 1)
    if _uses_query_progress(str(request_payload.get("attack_name", ""))):
        return _build_query_progress_payload(
            batch_index=1,
            total_batches=total_batches,
            current_queries=0,
            total_queries=int(request_payload.get("max_queries", 3000)) * max(batch_size, 1),
            batch_size=batch_size,
            completed_images=0,
            target_image_count=target_image_count,
        )
    return _build_progress_payload(
        batch_index=1,
        total_batches=total_batches,
        current_step=0,
        total_steps=_resolve_total_steps(
            str(request_payload.get("attack_name", "")),
            int(request_payload.get("max_iters", 1)),
            int(request_payload.get("binary_search_steps", 10)),
            int(request_payload.get("gamma", 10)),
        ),
        batch_size=batch_size,
        completed_images=0,
        target_image_count=target_image_count,
    )


def _resolve_progress_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    request_payload = payload.get("request", payload)
    return _build_initial_progress_from_payload(request_payload)


def _apply_event_state_to_task(task: dict[str, Any], payload: dict[str, Any]) -> None:
    payload_type = payload.get("type")
    if payload_type == "step":
        progress = payload.get("progress")
        if isinstance(progress, dict):
            task["progress"] = progress
            task["updated_at"] = time.time()
    elif payload_type == "status":
        progress = payload.get("progress")
        if isinstance(progress, dict):
            task["progress"] = progress
        status = payload.get("status")
        if isinstance(status, str):
            task["status"] = status
        updated_at = payload.get("updated_at")
        if isinstance(updated_at, (int, float)):
            task["updated_at"] = updated_at
    elif payload_type == "metric" and payload.get("name") == "batch_preview":
        preview = payload.get("value")
        if isinstance(preview, dict):
            previews = task.setdefault("batch_previews", [])
            if isinstance(previews, list):
                batch_index = preview.get("batch_index")
                replaced = False
                if isinstance(batch_index, int):
                    for item_index, existing in enumerate(previews):
                        if isinstance(existing, dict) and existing.get("batch_index") == batch_index:
                            previews[item_index] = preview
                            replaced = True
                            break
                if not replaced:
                    previews.append(preview)
            task["updated_at"] = time.time()
    elif payload_type == "metric" and payload.get("name") in SUMMARY_METRIC_NAMES:
        value = payload.get("value")
        if isinstance(value, (int, float)):
            summary = task.setdefault("perturbation_summary", {})
            if isinstance(summary, dict):
                summary[str(payload.get("name"))] = float(value)
            task["updated_at"] = time.time()


def _summarize_perturbation_norms(
    norms: dict[str, Any] | None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    if not isinstance(norms, dict):
        summary: dict[str, float] = {}
    else:
        summary = {}
        for key in ("linf_mean", "l2_mean", "l1_mean", "l0_mean", "rmsd_mean"):
            value = norms.get(key)
            if isinstance(value, (int, float)):
                summary[key] = float(value)
    if isinstance(metrics, dict):
        value = metrics.get("queries_mean")
        if isinstance(value, (int, float)):
            summary["queries_mean"] = float(value)
    return summary


def _release_cuda_memory() -> None:
    """Best-effort cleanup for long-running API workers after a task exits."""

    gc.collect()
    if not torch.cuda.is_available():
        return
    for device_index in range(torch.cuda.device_count()):
        try:
            torch.cuda.synchronize(device_index)
        except Exception:
            LOGGER.debug("CUDA synchronize failed during cleanup for cuda:%s.", device_index, exc_info=True)
    try:
        torch.cuda.empty_cache()
    except Exception:
        LOGGER.debug("CUDA empty_cache failed during cleanup.", exc_info=True)
    try:
        torch.cuda.ipc_collect()
    except Exception:
        LOGGER.debug("CUDA ipc_collect failed during cleanup.", exc_info=True)


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    """Return supported attack/model/dataset lists for the frontend."""

    return {
        "attacks": get_attacks_metadata(),
        "defenses": get_defenses_metadata(),
        "models": [
            {"value": "mlgcn", "label": "ML-GCN"},
            {"value": "mlliw", "label": "ML-LIW"},
        ],
        "datasets": sorted(SUPPORTED_DATASET_NAMES),
        "model_values": sorted(SUPPORTED_MODEL_NAMES),
    }


@app.get("/api/tasks/{task_id}")
def get_task_status(task_id: str) -> dict[str, Any]:
    """Read task status from the in-memory store."""

    task = _get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task ID not found.")
    return task


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: str) -> dict[str, Any]:
    """Request cancellation for a queued or running task."""

    task = _get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task ID not found.")

    status = str(task.get("status", ""))
    if status in {"succeeded", "failed", "cancelled"}:
        return {
            "task_id": task_id,
            "status": status,
            "progress": task.get("progress"),
        }

    cancel_event = TASK_CANCEL_EVENTS.setdefault(task_id, threading.Event())
    cancel_event.set()
    updated_at = time.time()
    next_status = "cancelled" if status == "queued" else "cancelling"
    progress = task.get("progress") or _resolve_progress_from_payload(task)
    patch: dict[str, Any] = {
        "status": next_status,
        "updated_at": updated_at,
        "progress": progress,
        "cancel_requested": True,
    }
    if next_status == "cancelled":
        patch["error"] = {
            "error_type": "TaskCancelledError",
            "error_code": "task_cancelled",
            "message": "任务已取消。",
            "details": {"progress": progress},
        }
    _patch_task(task_id, patch)
    _emit_task_event(
        task_id,
        {
            "type": "status",
            "task_id": task_id,
            "status": next_status,
            "updated_at": updated_at,
            "progress": progress,
            "message": "任务取消中。" if next_status == "cancelling" else "任务已取消。",
        },
    )
    return {
        "task_id": task_id,
        "status": next_status,
        "progress": progress,
    }


@app.post("/api/upload-checkpoint")
async def upload_checkpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a user checkpoint and return its resolved local path."""

    file_name = file.filename or ""
    lowered_name = file_name.lower()
    if not any(lowered_name.endswith(suffix) for suffix in ALLOWED_CHECKPOINT_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail="Only .pth and .pth.tar checkpoint files are supported.",
        )

    timestamp = int(time.time() * 1000)
    safe_name = Path(file_name).name
    upload_dir = UPLOAD_ROOT / time.strftime("%Y%m%d")
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = upload_dir / f"{timestamp}_{safe_name}"

    with target_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "file_name": safe_name,
        "checkpoint_path": str(target_path.resolve()),
    }


@app.websocket("/api/ws/tasks/{task_id}")
async def stream_task_events(task_id: str, websocket: WebSocket) -> None:
    """Push realtime task events (metrics/images/logs) to the frontend."""

    await websocket.accept()
    with TASK_STORE_LOCK:
        task = TASK_STORE.get(task_id)
        if task is None:
            await websocket.send_json({"type": "error", "message": "Task ID not found.", "task_id": task_id})
            await websocket.close(code=1008)
            return
        TASK_WS_CONNECTIONS.setdefault(task_id, set()).add(websocket)
        historical_events = list(task.get("events", []))

    for event in historical_events:
        await websocket.send_json(event)

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        with TASK_STORE_LOCK:
            sockets = TASK_WS_CONNECTIONS.get(task_id)
            if sockets is not None:
                sockets.discard(websocket)
                if not sockets:
                    TASK_WS_CONNECTIONS.pop(task_id, None)


@app.post("/api/attack")
def create_attack_task(
    payload: AttackTaskPayload,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """Create a background attack task and return its `task_id`."""

    task_id = str(uuid.uuid4())
    created_at = time.time()
    progress = _resolve_progress_from_payload(payload.model_dump())
    TASK_CANCEL_EVENTS[task_id] = threading.Event()
    _set_task(
        task_id,
        {
            "task_id": task_id,
            "status": "queued",
            "created_at": created_at,
            "updated_at": created_at,
            "request": payload.model_dump(),
            "result": None,
            "error": None,
            "progress": progress,
            "cancel_requested": False,
            "batch_previews": [],
            "events": [],
        },
    )
    _emit_task_event(
        task_id,
        {
            "type": "status",
            "task_id": task_id,
            "status": "queued",
            "updated_at": created_at,
            "progress": progress,
        },
    )
    background_tasks.add_task(_run_attack_task, task_id, payload.model_dump())
    return {"task_id": task_id, "status": "queued", "progress": progress}


@app.post("/api/defense")
def create_defense_task(
    payload: DefenseTaskPayload,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    """Create a background defense training task and return its `task_id`."""

    task_id = str(uuid.uuid4())
    created_at = time.time()
    progress = _build_defense_progress(epoch=0, total_epochs=payload.epochs, mAP=0.0)
    TASK_CANCEL_EVENTS[task_id] = threading.Event()
    _set_task(
        task_id,
        {
            "task_id": task_id,
            "status": "queued",
            "created_at": created_at,
            "updated_at": created_at,
            "request": payload.model_dump(),
            "result": None,
            "error": None,
            "progress": progress,
            "cancel_requested": False,
            "batch_previews": [],
            "events": [],
        },
    )
    _emit_task_event(
        task_id,
        {
            "type": "status",
            "task_id": task_id,
            "status": "queued",
            "updated_at": created_at,
            "progress": progress,
        },
    )
    background_tasks.add_task(_run_defense_task, task_id, payload.model_dump())
    return {"task_id": task_id, "status": "queued", "progress": progress}


def _run_attack_task(task_id: str, payload: dict[str, Any]) -> None:
    request = None
    model_provider = None
    dataset_provider = None
    memory_reporter = None
    websocket_reporter = None
    reporter = None
    engine = None
    result = None
    cancel_event = TASK_CANCEL_EVENTS.setdefault(task_id, threading.Event())
    total_steps = _resolve_total_steps(
        str(payload.get("attack_name", "")),
        int(payload.get("max_iters", 1)),
        int(payload.get("binary_search_steps", 10)),
        int(payload.get("gamma", 10)),
    )
    batch_size = int(payload.get("batch_size", 1))
    sample_count = payload.get("sample_count")
    target_image_count = int(sample_count) if sample_count not in (None, "") else batch_size
    total_batches = max((target_image_count + batch_size - 1) // batch_size, 1)
    uses_query_progress = _uses_query_progress(str(payload.get("attack_name", "")))
    initial_progress = _build_initial_progress_from_payload(payload)
    if cancel_event.is_set():
        cancelled_time = time.time()
        _patch_task(
            task_id,
            {
                "status": "cancelled",
                "updated_at": cancelled_time,
                "progress": initial_progress,
                "cancel_requested": True,
                "error": {
                    "error_type": "TaskCancelledError",
                    "error_code": "task_cancelled",
                    "message": "任务已取消。",
                    "details": {"progress": initial_progress},
                },
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "cancelled",
                "updated_at": cancelled_time,
                "progress": initial_progress,
                "message": "任务已取消。",
            },
        )
        TASK_CANCEL_EVENTS.pop(task_id, None)
        return

    running_time = time.time()
    _patch_task(
        task_id,
        {
            "status": "running",
            "updated_at": running_time,
            "progress": initial_progress,
        },
    )
    _emit_task_event(
        task_id,
        {
            "type": "status",
            "task_id": task_id,
            "status": "running",
            "updated_at": running_time,
            "progress": initial_progress,
        },
    )
    try:
        request = AttackRequest(
            attack_name=payload["attack_name"],
            model_name=payload["model_name"],
            dataset_name=payload["dataset_name"],
            attack_mode=payload["attack_mode"],
            norm=payload["norm"],
            epsilon=payload["epsilon"],
            step_size=payload["step_size"],
            max_iters=payload["max_iters"],
            momentum=payload["momentum"],
            random_start=payload["random_start"],
            device=payload["device"],
            seed=payload.get("seed"),
            checkpoint_path=payload.get("checkpoint_path"),
            input_size=tuple(payload["input_size"]),
            clip_bounds=tuple(payload["clip_bounds"]),
            threshold=payload["threshold"],
            save_intermediate=payload.get("save_intermediate", False),

            extra_params={
                "cancel_event": cancel_event,
                "batch_size": batch_size,
                "sample_count": payload.get("sample_count"),
                "dataset_split": payload.get("dataset_split"),
                "target_strategy": payload.get("target_strategy"),
                "require_clean_correct": True,
                **(
                    {"max_l2_success": float(payload["max_l2_success"])}
                    if payload.get("max_l2_success") not in (None, "")
                    else {}
                ),
                **(
                    {"success_norm": str(payload["success_norm"])}
                    if payload.get("success_norm") not in (None, "")
                    else {}
                ),
                **(
                    {"success_norm_threshold": float(payload["success_norm_threshold"])}
                    if payload.get("success_norm_threshold") not in (None, "")
                    else {}
                ),
                **(
                    {"target_label_index": int(payload["target_label_index"])}
                    if payload.get("target_label_index") not in (None, "")
                    else {}
                ),
                "binary_search_steps": int(payload.get("binary_search_steps", 10)),
                "learning_rate": float(payload.get("learning_rate", 0.01)),
                "initial_const": float(payload.get("initial_const", 1e5)),
                "confidence": float(payload.get("confidence", 0.0)),
                "theta": float(payload.get("theta", 1.0)),
                "gamma": int(payload.get("gamma", 10)),
                "max_queries": int(payload.get("max_queries", 3000)),
                "init_attempts": int(payload.get("init_attempts", 100)),
                "tol": float(payload.get("tol", 0.01)),
                "l2_threshold": (
                    None if payload.get("l2_threshold") in (None, "") else float(payload.get("l2_threshold"))
                ),
                "early_stop_threshold": (
                    None
                    if payload.get("early_stop_threshold") in (None, "")
                    else float(payload.get("early_stop_threshold"))
                ),
                "init_num_evals": int(payload.get("init_num_evals", 100)),
                "max_num_evals": int(payload.get("max_num_evals", 10000)),
                **(
                    {"search_gamma": float(payload["search_gamma"])}
                    if payload.get("search_gamma") not in (None, "")
                    else {}
                ),
                "sub_dim": int(payload.get("sub_dim", 75)),
                "grad_estimator_batch_size": int(payload.get("grad_estimator_batch_size", 40)),
                "sigma": float(payload.get("sigma", 0.0002)),
                "mu": float(payload.get("mu", 0.6)),
                "p_init": float(payload.get("p_init", 0.05)),
                **(
                    {"max_changes": int(payload["max_changes"])}
                    if payload.get("max_changes") not in (None, "")
                    else {}
                ),
                "simba_seed": int(payload.get("simba_seed", 123)),
                "zoo_finite_diff": float(payload.get("zoo_finite_diff", 0.5)),
                "zoo_query_batch_size": int(payload.get("zoo_query_batch_size", 8)),
                **(
                    {"low_dim_size": int(payload["low_dim_size"])}
                    if payload.get("low_dim_size") not in (None, "")
                    else {}
                ),
                **(
                    {"spatial_factor": float(payload["spatial_factor"])}
                    if payload.get("spatial_factor") not in (None, "")
                    else {}
                ),
                **(
                    {"lp_threshold_step": float(payload["lp_threshold_step"])}
                    if payload.get("lp_threshold_step") not in (None, "")
                    else {}
                ),
                **(
                    {"lp_min_threshold": float(payload["lp_min_threshold"])}
                    if payload.get("lp_min_threshold") not in (None, "")
                    else {}
                ),
                **(
                    {"lp_stall_iters": int(payload["lp_stall_iters"])}
                    if payload.get("lp_stall_iters") not in (None, "")
                    else {}
                ),
                **(
                    {"lp_time_limit": float(payload["lp_time_limit"])}
                    if payload.get("lp_time_limit") not in (None, "")
                    else {}
                ),
                **(
                    {"lp_box_bound": float(payload["lp_box_bound"])}
                    if payload.get("lp_box_bound") not in (None, "")
                    else {}
                ),
                **(
                    {"init_max_queries": int(payload["init_max_queries"])}
                    if payload.get("init_max_queries") not in (None, "")
                    else {}
                ),
                "surfree_bs_gamma": float(payload.get("surfree_bs_gamma", 0.01)),
                "surfree_bs_max_iteration": int(payload.get("surfree_bs_max_iteration", 10)),
                "surfree_theta_max": float(payload.get("surfree_theta_max", 30.0)),
                "surfree_n_ortho": int(payload.get("surfree_n_ortho", 100)),
                "surfree_rho": float(payload.get("surfree_rho", 0.98)),
                "surfree_t": int(payload.get("surfree_t", 1)),
            },
        )
        model_provider = CatalogModelProvider()
        dataset_provider = CatalogDatasetProvider()
        memory_reporter = MemoryReporter()
        websocket_reporter = WebSocketReporter(
            task_id=task_id,
            sender=_broadcast_task_event,
            loop=APP_EVENT_LOOP,
        )
        reporter = CompositeReporter(memory_reporter, websocket_reporter)
        engine = AttackEngine(
            model_provider=model_provider,
            dataset_provider=dataset_provider,
            reporter=reporter,
        )
        result = engine.run(request)
        finished_time = time.time()
        perturbation_summary = _summarize_perturbation_norms(result.perturbation_norms, result.metrics)
        if uses_query_progress:
            final_progress = _build_query_progress_payload(
                batch_index=max(result.total_batch_count, 1),
                total_batches=max(result.total_batch_count, 1),
                current_queries=int(payload.get("max_queries", 3000)) * max(batch_size, 1),
                total_queries=int(payload.get("max_queries", 3000)) * max(batch_size, 1),
                batch_size=batch_size,
                completed_images=result.processed_image_count,
                target_image_count=result.processed_image_count,
            )
        else:
            final_progress = _build_progress_payload(
                batch_index=max(result.total_batch_count, 1),
                total_batches=max(result.total_batch_count, 1),
                current_step=total_steps,
                total_steps=total_steps,
                batch_size=batch_size,
                completed_images=result.processed_image_count,
                target_image_count=result.processed_image_count,
            )
        _patch_task(
            task_id,
            {
                "status": "succeeded",
                "result": result.to_summary_dict(),
                "metrics": result.metrics,
                "perturbation_summary": perturbation_summary,
                "updated_at": finished_time,
                "progress": final_progress,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "succeeded",
                "updated_at": finished_time,
                "success_rate": result.success_rate,
                "perturbation_summary": perturbation_summary,
                "progress": final_progress,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "metric",
                "task_id": task_id,
                "name": "success_rate",
                "value": result.success_rate,
            },
        )
    except TaskCancelledError as error:  # pragma: no cover - runtime safety path
        cancelled_time = time.time()
        progress = error.details.get("progress") if isinstance(error.details, dict) else None
        if not isinstance(progress, dict):
            progress = _get_task(task_id).get("progress") if _get_task(task_id) is not None else initial_progress
        mapped_error = _build_error_payload(error)
        _patch_task(
            task_id,
            {
                "status": "cancelled",
                "error": mapped_error,
                "updated_at": cancelled_time,
                "progress": progress,
                "cancel_requested": True,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "cancelled",
                "updated_at": cancelled_time,
                "error": mapped_error,
                "progress": progress,
                "message": "任务已取消。",
            },
        )
    except Exception as error:  # pragma: no cover - runtime safety path
        failed_time = time.time()
        LOGGER.exception("Attack task failed task_id=%s", task_id)
        mapped_error = _build_error_payload(error)
        _patch_task(
            task_id,
            {
                "status": "failed",
                "error": mapped_error,
                "updated_at": failed_time,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "failed",
                "updated_at": failed_time,
                "error": mapped_error,
            },
        )
    finally:
        request = None
        model_provider = None
        dataset_provider = None
        memory_reporter = None
        websocket_reporter = None
        reporter = None
        engine = None
        result = None
        _release_cuda_memory()
        TASK_CANCEL_EVENTS.pop(task_id, None)


def _run_defense_task(task_id: str, payload: dict[str, Any]) -> None:
    request = None
    model_provider = None
    dataset_provider = None
    memory_reporter = None
    websocket_reporter = None
    reporter = None
    engine = None
    result = None
    cancel_event = TASK_CANCEL_EVENTS.setdefault(task_id, threading.Event())
    total_epochs = int(payload.get("epochs", 100))
    initial_progress = _build_defense_progress(epoch=0, total_epochs=total_epochs, mAP=0.0)

    if cancel_event.is_set():
        cancelled_time = time.time()
        _patch_task(
            task_id,
            {
                "status": "cancelled",
                "updated_at": cancelled_time,
                "progress": initial_progress,
                "cancel_requested": True,
                "error": {
                    "error_type": "TaskCancelledError",
                    "error_code": "task_cancelled",
                    "message": "任务已取消。",
                    "details": {"progress": initial_progress},
                },
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "cancelled",
                "updated_at": cancelled_time,
                "progress": initial_progress,
                "message": "任务已取消。",
            },
        )
        TASK_CANCEL_EVENTS.pop(task_id, None)
        return

    running_time = time.time()
    _patch_task(
        task_id,
        {
            "status": "running",
            "updated_at": running_time,
            "progress": initial_progress,
        },
    )
    _emit_task_event(
        task_id,
        {
            "type": "status",
            "task_id": task_id,
            "status": "running",
            "updated_at": running_time,
            "progress": initial_progress,
        },
    )

    try:
        request = DefenseRequest(
            defense_name=payload["defense_name"],
            model_name=payload["model_name"],
            dataset_name=payload["dataset_name"],
            device=payload["device"],
            seed=payload.get("seed"),
            checkpoint_path=payload.get("checkpoint_path"),
            extra_params={
                "cancel_event": cancel_event,
                "epochs": int(payload.get("epochs", 100)),
                "batch_size": int(payload.get("batch_size", 16)),
                "lr": float(payload.get("lr", 0.01)),
                "lrp": float(payload.get("lrp", 0.1)),
                "momentum": float(payload.get("momentum", 0.9)),
                "weight_decay": float(payload.get("weight_decay", 1e-4)),
                "model_num": int(payload.get("model_num", 3)),
                "para_norm": float(payload.get("para_norm", 0.06)),
                "para_cos": float(payload.get("para_cos", 0.06)),
                "div_weight": float(payload.get("div_weight", 0.1)),
                "eq_weight": float(payload.get("eq_weight", 10.0)),
                "proj_weight": float(payload.get("proj_weight", 0.5)),
                "entropy_weight": float(payload.get("entropy_weight", 2.0)),
                "det_weight": float(payload.get("det_weight", 0.5)),
                "epoch_step": list(payload.get("epoch_step", [40])),
                "save_path": str(payload.get("save_path", "")),
                "image_size": int(payload.get("image_size", 448)),
                "workers": int(payload.get("workers", 0)),
                **(
                    {"eval_attack_name": str(payload["eval_attack_name"])}
                    if payload.get("eval_attack_name") not in (None, "")
                    else {}
                ),
                "eval_sample_count": int(payload.get("eval_sample_count", 100)),
                "eval_target_strategy": str(payload.get("eval_target_strategy") or "hide_all"),
                **(
                    {"eval_epsilon": float(payload["eval_epsilon"])}
                    if payload.get("eval_epsilon") not in (None, "")
                    else {}
                ),
                **(
                    {"eval_max_iters": int(payload["eval_max_iters"])}
                    if payload.get("eval_max_iters") not in (None, "")
                    else {}
                ),
                **(
                    {"eval_max_queries": int(payload["eval_max_queries"])}
                    if payload.get("eval_max_queries") not in (None, "")
                    else {}
                ),
            },
        )
        model_provider = CatalogModelProvider()
        dataset_provider = CatalogDatasetProvider()
        memory_reporter = MemoryReporter()
        websocket_reporter = WebSocketReporter(
            task_id=task_id,
            sender=_broadcast_task_event,
            loop=APP_EVENT_LOOP,
        )
        reporter = CompositeReporter(memory_reporter, websocket_reporter)
        engine = DefenseEngine(
            model_provider=model_provider,
            dataset_provider=dataset_provider,
            reporter=reporter,
        )
        result = engine.run(request, cancel_event)
        finished_time = time.time()
        final_progress = _build_defense_progress(
            epoch=total_epochs,
            total_epochs=total_epochs,
            mAP=float(result.get("best_mAP", 0.0)),
        )
        _patch_task(
            task_id,
            {
                "status": "succeeded",
                "result": result,
                "updated_at": finished_time,
                "progress": final_progress,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "succeeded",
                "updated_at": finished_time,
                "progress": final_progress,
                "best_mAP": result.get("best_mAP"),
                "saved_files": result.get("saved_files"),
            },
        )
    except TaskCancelledError as error:  # pragma: no cover - runtime safety path
        cancelled_time = time.time()
        progress = error.details.get("progress") if isinstance(error.details, dict) else None
        if not isinstance(progress, dict):
            progress = _get_task(task_id).get("progress") if _get_task(task_id) is not None else initial_progress
        mapped_error = _build_error_payload(error)
        _patch_task(
            task_id,
            {
                "status": "cancelled",
                "error": mapped_error,
                "updated_at": cancelled_time,
                "progress": progress,
                "cancel_requested": True,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "cancelled",
                "updated_at": cancelled_time,
                "error": mapped_error,
                "progress": progress,
                "message": "任务已取消。",
            },
        )
    except Exception as error:  # pragma: no cover - runtime safety path
        failed_time = time.time()
        LOGGER.exception("Defense task failed task_id=%s", task_id)
        mapped_error = _build_error_payload(error)
        _patch_task(
            task_id,
            {
                "status": "failed",
                "error": mapped_error,
                "updated_at": failed_time,
            },
        )
        _emit_task_event(
            task_id,
            {
                "type": "status",
                "task_id": task_id,
                "status": "failed",
                "updated_at": failed_time,
                "error": mapped_error,
            },
        )
    finally:
        request = None
        model_provider = None
        dataset_provider = None
        memory_reporter = None
        websocket_reporter = None
        reporter = None
        engine = None
        result = None
        _release_cuda_memory()
        TASK_CANCEL_EVENTS.pop(task_id, None)


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the minimal frontend page."""

    return FileResponse(WEB_ROOT / "index_app.html")
