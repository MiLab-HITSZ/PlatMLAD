"""诊断并修复 resource_catalog.json —— 保留用户原始路径，只修结构 + 校验文件实体。

在服务器上、attack_system 目录下、激活 py310 后运行：
    cd ~/mlblack/system/attack_system-feature-kimi/attack_system
    python fix_resource_catalog.py

它做四件事：
  1. 读取现有 resource_catalog.json（含你配置的 MLAE_random 路径），不改动任何路径内容
  2. 诊断顶层是否含 'models' 键；若缺失，仅把 mlgcn/mlliw 包裹进 'models'（备份原文件）
  3. 逐条校验 JSON 里引用的 checkpoint/adj/word_vec 文件在磁盘上是否真实存在
  4. 模拟 API 加载，打印真实生效路径 + 存在性，并打印启动 API 必须的环境变量
"""
import json
import os
import shutil
from pathlib import Path

# ---- 1. 定位 JSON ----
candidates = [
    Path.cwd() / "resource_catalog.json",
    Path("/home/czj/mlblack/system/attack_system-feature-kimi/attack_system/resource_catalog.json"),
]
json_path = next((p for p in candidates if p.exists()), candidates[0])
print("使用 JSON 路径:", json_path)
if not json_path.exists():
    raise SystemExit(f"找不到 resource_catalog.json：{json_path}")

data = json.loads(json_path.read_text(encoding="utf-8"))

# ---- 2. 诊断结构 ----
top_keys = list(data.keys())
has_models = "models" in data
print("JSON 顶层键:", top_keys)
print("是否含有 'models' 顶层键:", has_models)

# ---- 3. 缺 'models' 则仅做结构迁移（保留全部原始路径内容）----
if not has_models:
    models = {}
    for k, v in list(data.items()):
        if k == "datasets":
            continue
        if isinstance(v, dict):
            models[k] = v
    new_data = {"models": models}
    if "datasets" in data:
        new_data["datasets"] = data["datasets"]
    backup = json_path.with_suffix(".json.bak")
    shutil.copy(json_path, backup)
    json_path.write_text(json.dumps(new_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已把模型配置包裹进 'models' 键（路径内容原样保留），备份 ->", backup)
    data = new_data
else:
    print("结构正确，无需迁移。")

# ---- 4. 逐条校验 JSON 里引用的文件是否真的存在于磁盘 ----
print("\n=== 校验 JSON 中引用的文件实体 ===")
models_block = data.get("models", {})
missing_any = False
for model_name, datasets in models_block.items():
    if not isinstance(datasets, dict):
        continue
    for ds_name, cfg in datasets.items():
        if not isinstance(cfg, dict):
            continue
        label = f"{model_name}/{ds_name}"
        for field in ("checkpoint", "adj", "word_vec"):
            raw = cfg.get(field, cfg.get(field + "_path"))
            if raw is None:
                continue
            p = Path(os.path.expandvars(str(raw))).expanduser()
            exists = p.exists()
            missing_any = missing_any or not exists
            print(f"  [{label}] {field:10s} exists={exists}  {p}")

# ---- 5. 模拟 API 加载，打印真实生效路径 ----
os.environ["ATTACK_SYSTEM_RESOURCE_CATALOG"] = str(json_path.resolve())
from adv_lib.library.models.config import build_default_catalog

cat = build_default_catalog()
print("\n=== 模拟 API 加载后的生效路径（必须全部 exists=True）===")
ok = True
for (m, ds), cfg in cat.items():
    if m != "mlgcn":
        continue
    a = cfg.adj_path.exists()
    w = cfg.word_vec_path.exists()
    c = cfg.builtin_checkpoint_path.exists()
    ok = ok and a and w and c
    print(f"[{m}/{ds}]")
    print(f"  adj       = {cfg.adj_path}  exists={a}")
    print(f"  word_vec  = {cfg.word_vec_path}  exists={w}")
    print(f"  checkpoint= {cfg.builtin_checkpoint_path}  exists={c}")

print("\n=== 启动 API 前，必须在 API 进程环境里设置 ===")
print(f'export ATTACK_SYSTEM_RESOURCE_CATALOG="{json_path.resolve()}"')
if missing_any:
    print("\n⚠️ 上面有 JSON 引用的文件在磁盘上不存在——即便结构/环境变量都修好，也会继续报 adjacency 缺失。")
    print("   请确认 MLAE_random 下的文件是否还在；若已挪动，把 JSON 里对应路径改成现位置即可。")
elif not ok:
    print("\n⚠️ 仍有资源文件不存在，请检查上面的路径。")
else:
    print("\n✅ 结构与文件实体均就位。设置好环境变量后重启 API 即可。")
