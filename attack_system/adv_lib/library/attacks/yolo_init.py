"""仅标签黑盒攻击的初始对抗样本生成（隐藏单标签：YOLO 粘贴初始化）。

移植自 work2_multi_label_blackbox_attacks.py 的
`_yolo_initial_adversarial_paste` / `_random_initial_adversarial` /
`_generate_initial_adversarial`（GenBig 式粘贴初始化）。

YOLOv3（Keras/TF1.14）运行在旧 py36 环境的子进程中
（tools/yolo_detect_server.py），平台主进程通过 stdin/stdout JSON 行协议
获取检测框；对抗性判定使用平台内的受害者模型，生成的初始对抗样本只在
内存中传递，不落盘。

环境变量：
  ATTACK_SYSTEM_YOLO_PYTHON  py36 解释器路径（默认 ~/anaconda3/envs/py36/bin/python）
  ATTACK_SYSTEM_YOLO_ROOT    yolo_master 目录（默认 /home/czj/mlblack/NEW/yolo_master）
  ATTACK_SYSTEM_YOLO_GPU     YOLO 使用的 GPU 编号（默认 0）
  ATTACK_SYSTEM_YOLO_TIMEOUT 单次检测超时秒数（默认 120）
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from adv_lib.core.constants import TARGETED, TARGET_STRATEGY_HIDE_SINGLE, TARGET_STRATEGY_SINGLE_HIDE_RANDOM
from adv_lib.schemas.attack_request import AttackRequest

_BRIDGE_SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "yolo_detect_server.py"
_HIDE_SINGLE_STRATEGIES = {TARGET_STRATEGY_HIDE_SINGLE, TARGET_STRATEGY_SINGLE_HIDE_RANDOM}
# 仅标签攻击支持 hide_single 的数据集（YOLO 为 VOC 20 类检测器）
HIDE_SINGLE_DATASETS = ("voc2007", "voc2012")


class YoloUnavailableError(RuntimeError):
    """YOLO 桥接进程不可用。"""


def _default_yolo_python() -> str:
    return str(Path.home() / "anaconda3" / "envs" / "py36" / "bin" / "python")


def _default_yolo_root() -> str:
    return "/home/czj/mlblack/NEW/yolo_master"


class YoloBridge:
    """py36 YOLO 检测子进程客户端（懒启动、行协议、内存缓存）。"""

    _instance: "YoloBridge | None" = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "YoloBridge":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self.python = os.environ.get("ATTACK_SYSTEM_YOLO_PYTHON", _default_yolo_python())
        self.yolo_root = os.environ.get("ATTACK_SYSTEM_YOLO_ROOT", _default_yolo_root())
        self.gpu = os.environ.get("ATTACK_SYSTEM_YOLO_GPU", "0")
        self.timeout = float(os.environ.get("ATTACK_SYSTEM_YOLO_TIMEOUT", "120"))
        self._process: subprocess.Popen | None = None
        self._responses: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self._pending: dict[int, dict[str, Any]] = {}
        self._next_id = 0
        self._io_lock = threading.Lock()
        self._cache: dict[str, list[list[Any]]] = {}

    def available(self) -> bool:
        return (
            Path(self.python).exists()
            and Path(self.yolo_root).is_dir()
            and _BRIDGE_SCRIPT.exists()
        )

    def _reader_loop(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for raw in iter(process.stdout.readline, b""):
            try:
                message = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            self._responses.put(message)

    def _ensure_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if not self.available():
            raise YoloUnavailableError(
                "YOLO 初始化不可用：请检查 ATTACK_SYSTEM_YOLO_PYTHON / ATTACK_SYSTEM_YOLO_ROOT 配置。"
            )
        self._process = subprocess.Popen(
            [
                self.python,
                str(_BRIDGE_SCRIPT),
                "--yolo-root",
                self.yolo_root,
                "--gpu",
                self.gpu,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._reader_loop, args=(self._process,), daemon=True).start()
        atexit.register(self._kill)
        try:
            message = self._responses.get(timeout=max(self.timeout, 300.0))
        except queue.Empty as exc:
            self._kill()
            raise YoloUnavailableError("YOLO 桥接进程启动超时。") from exc
        if not message.get("ready"):
            self._kill()
            raise YoloUnavailableError(f"YOLO 桥接进程启动失败：{message}")

    def _kill(self) -> None:
        if self._process is not None:
            try:
                self._process.kill()
            except Exception:
                pass
        self._process = None

    def detect(self, image_path: str) -> list[list[Any]]:
        """返回 [[label, left, top, right, bottom], ...]；结果进程内缓存。"""

        cached = self._cache.get(image_path)
        if cached is not None:
            return cached
        with self._io_lock:
            cached = self._cache.get(image_path)
            if cached is not None:
                return cached
            self._ensure_process()
            assert self._process is not None and self._process.stdin is not None
            request_id = self._next_id
            self._next_id += 1
            try:
                self._process.stdin.write(
                    (json.dumps({"id": request_id, "image": image_path}) + "\n").encode("utf-8")
                )
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                self._kill()
                raise YoloUnavailableError("YOLO 桥接进程管道断裂。") from exc
            while True:
                pending = self._pending.pop(request_id, None)
                if pending is not None:
                    message = pending
                else:
                    try:
                        message = self._responses.get(timeout=self.timeout)
                    except queue.Empty as exc:
                        self._kill()
                        raise YoloUnavailableError("YOLO 检测超时。") from exc
                if message.get("id") == request_id:
                    break
                if "id" in message:
                    self._pending[message["id"]] = message
            if "error" in message:
                raise YoloUnavailableError(f"YOLO 检测失败：{message['error']}")
            boxes = message.get("boxes", [])
            self._cache[image_path] = boxes
            return boxes


def _find_object_crop(
    *,
    label: str,
    donor_paths: list[str],
    bridge: YoloBridge,
    rng: np.random.RandomState | None = None,
) -> Image.Image | None:
    """从随机起点扫描供体图片，找到第一个含指定类别检测框的裁剪块。"""

    if not donor_paths:
        return None
    offset = int((rng or np.random).randint(0, len(donor_paths)))
    for step in range(len(donor_paths)):
        path = donor_paths[(offset + step) % len(donor_paths)]
        try:
            boxes = bridge.detect(path)
        except YoloUnavailableError:
            raise
        except Exception:
            continue
        for box in boxes:
            if box[0] == label:
                try:
                    image = Image.open(path).convert("RGB")
                    return image.crop((box[1], box[2], box[3], box[4]))
                except Exception:
                    break
    return None


def yolo_paste_initial_adversarial(
    *,
    predict_binary: Callable[[np.ndarray], bool],
    x: np.ndarray,
    target_bin: np.ndarray,
    donor_paths: list[str],
    label_names: list[str],
    bridge: YoloBridge,
    max_tries: int = 200,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[np.ndarray | None, int]:
    """GenBig 式 YOLO 粘贴初始化（移植自 work2 `_yolo_initial_adversarial_paste`）。

    x: (C, H, W) float [0,1]；target_bin: (L,) {0,1}。
    返回 (初始对抗样本或 None, 消耗的查询数)。
    """

    positives = np.argwhere(np.asarray(target_bin) > 0).flatten()
    if positives.size == 0:
        return None, 0
    img_rows, img_cols = x.shape[1], x.shape[2]
    queries = 0
    rng = np.random
    for _ in range(max_tries):
        if cancel_check is not None:
            cancel_check()
        canvas = Image.fromarray(
            np.uint8(np.transpose(x, (1, 2, 0)) * 255.0)
        ).convert("RGB")
        placed_boxes: list[list[int]] = []
        for flag in positives:
            if not (0 <= flag < len(label_names)):
                continue
            part = _find_object_crop(
                label=label_names[flag],
                donor_paths=donor_paths,
                bridge=bridge,
                rng=rng,
            )
            if part is None or part.size[0] >= img_cols or part.size[1] >= img_rows:
                continue
            placed = None
            for _pos_try in range(20):
                x1 = int(rng.uniform(0, max(1, img_cols - part.size[0])))
                y1 = int(rng.uniform(0, max(1, img_rows - part.size[1])))
                candidate = [x1, y1, x1 + part.size[0], y1 + part.size[1]]
                conflict = False
                for box in placed_boxes:
                    if (candidate[0] > box[0] and candidate[0] < box[2]) or (
                        candidate[1] > box[1] and candidate[1] < box[3]
                    ):
                        conflict = True
                        break
                if not conflict:
                    placed_boxes.append(candidate)
                    placed = candidate
                    break
            if placed is None:
                continue
            canvas.paste(part, (placed[0], placed[1]))
        candidate_array = np.transpose(
            np.asarray(canvas, dtype=np.float32) / 255.0, (2, 0, 1)
        )
        candidate_array = np.clip(candidate_array, 0.0, 1.0)
        queries += 1
        if predict_binary(candidate_array):
            return candidate_array, queries
    return None, queries


def random_initial_adversarial(
    *,
    predict_binary: Callable[[np.ndarray], bool],
    x: np.ndarray,
    max_attempts: int = 200,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[np.ndarray | None, int]:
    """随机混合噪声初始化（移植自 work2 `_random_initial_adversarial`）。"""

    for attempt in range(1, max_attempts + 1):
        if cancel_check is not None:
            cancel_check()
        noise = np.random.uniform(0.0, 1.0, size=x.shape).astype(np.float32)
        blended = 0.2 * x + 0.8 * noise
        if predict_binary(blended):
            return blended, attempt
    return None, max_attempts


def resolve_donor_image_paths(request: AttackRequest) -> list[str]:
    """从数据集 catalog 配置解析供体图片目录并列出图片。"""

    from adv_lib.library.datasets.config import get_dataset_variant_config
    from adv_lib.library.models.config import normalize_dataset_name

    dataset_name = normalize_dataset_name(request.dataset_name or "")
    config = get_dataset_variant_config(dataset_name=dataset_name, catalog=None)
    if config.images_dir_template is None:
        return []
    split = request.extra_params.get("dataset_split") or config.default_split
    try:
        images_dir = config.resolve_path_template(config.images_dir_template, split=str(split))
    except Exception:
        return []
    if not images_dir.is_dir():
        return []
    paths = sorted(
        str(path)
        for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    return paths


def make_predict_binary(
    *,
    probability_model: torch.nn.Module,
    device: torch.device,
    target_bin: np.ndarray,
    query_counter: list[int] | None = None,
) -> Callable[[np.ndarray], bool]:
    """构造"预测是否与目标向量精确一致"的判定函数（每次判定计一次查询）。"""

    target = np.asarray(target_bin).astype(np.int64)

    def predict(array_chw: np.ndarray) -> bool:
        tensor = torch.as_tensor(array_chw, device=device, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            prediction = (probability_model(tensor) >= 0.5).cpu().numpy().astype(np.int64)
        if query_counter is not None:
            query_counter[0] += 1
        return bool(np.all(prediction[0] == target))

    return predict


def resolve_initial_adversarial(
    *,
    request: AttackRequest,
    probability_model: torch.nn.Module,
    device: torch.device,
    sample_chw: np.ndarray,
    target_bin: np.ndarray | None,
    label_names: list[str],
    cancel_check: Callable[[], None] | None = None,
    max_queries: int = 200,
) -> tuple[np.ndarray | None, int, str]:
    """按目标策略为仅标签攻击生成初始对抗样本。

    返回 (初始样本 CHW np 或 None, 查询数, 初始化方式)。
    - hide_single：YOLO 粘贴初始化（失败后用剩余预算回退随机噪声）；
    - hide_all：随机混合噪声初始化（使模型输出 0 个标签的随机扰动）；
    两者共享 max_queries 查询预算，预算内无法生成有效初始对抗样本时
    返回 None（调用方应将该样本直接判为攻击失败并跳过）；
    其他模式返回 None 且方式为 internal，由各攻击沿用自身的内部初始化。
    """

    strategy = str(request.extra_params.get("target_strategy") or "").strip()
    if request.attack_mode != TARGETED or target_bin is None:
        return None, 0, "internal"

    query_counter = [0]
    predict_binary = make_predict_binary(
        probability_model=probability_model,
        device=device,
        target_bin=target_bin,
        query_counter=query_counter,
    )
    budget = max(int(max_queries), 1)
    if strategy in _HIDE_SINGLE_STRATEGIES:
        bridge = YoloBridge.get()
        if bridge.available():
            donor_paths = resolve_donor_image_paths(request)
            try:
                init, _ = yolo_paste_initial_adversarial(
                    predict_binary=predict_binary,
                    x=np.asarray(sample_chw, dtype=np.float32),
                    target_bin=np.asarray(target_bin),
                    donor_paths=donor_paths,
                    label_names=label_names,
                    bridge=bridge,
                    max_tries=budget,
                    cancel_check=cancel_check,
                )
                if init is not None:
                    return init, query_counter[0], "yolo_paste"
            except YoloUnavailableError:
                pass
        remaining = max(budget - query_counter[0], 1)
        init, _ = random_initial_adversarial(
            predict_binary=predict_binary,
            x=np.asarray(sample_chw, dtype=np.float32),
            max_attempts=remaining,
            cancel_check=cancel_check,
        )
        if init is not None:
            return init, query_counter[0], "random_blend"
        return None, query_counter[0], "failed"
    if strategy == "hide_all":
        init, _ = random_initial_adversarial(
            predict_binary=predict_binary,
            x=np.asarray(sample_chw, dtype=np.float32),
            max_attempts=budget,
            cancel_check=cancel_check,
        )
        if init is not None:
            return init, query_counter[0], "random_blend"
        return None, query_counter[0], "failed"
    return None, 0, "internal"
