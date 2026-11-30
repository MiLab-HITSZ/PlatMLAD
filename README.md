# 多标签对抗鲁棒性测评平台 - PlatMLAD v0.1

PlatMLAD 是一个针对多标签图像分类模型的鲁棒性测评平台。它通过浏览器提供统一的算法配置、任务提交、实时监控与结果可视化能力，将白盒梯度攻击、黑盒查询攻击、完全黑盒攻击及对抗防御训练纳入同一框架，并以注册表机制与资源目录化配置保证算法可扩展、数据集与模型可灵活接入。平台采用表现层—业务逻辑层—数据持久层的三层架构，后端以 FastAPI 提供 REST API 与 WebSocket 服务、以攻击/防御引擎统一调度任务，前端基于 Vue3 与 ECharts 实现秒级指标推送与图表展示，使研究人员能够便捷、稳定、可复现地开展多标签模型的对抗鲁棒性测评与攻防算法对比。

## 快速了解

这是一个基于 Python、PyTorch、FastAPI 和单文件 Vue3 前端的多标签对抗攻击与防御训练系统。后端入口在 `attack_system/api.py`，前端页面在 `attack_system/web/index_app.html`。

> 重要：真正可运行的 Python 项目根目录是 `attack_system/`。下面所有安装、测试、启动命令都需要先进入这个目录。

## 快速启动

### 1. 准备 Python 环境

建议使用 Python 3.10+。如果你已经有 conda 环境，例如本机的 `RAG` 环境，可以直接激活：

```powershell
conda activate RAG
cd D:\codes\attack_system\attack_system
```

如果是在 Linux 服务器上：

```bash
cd /path/to/attack_system/attack_system
```

安装项目依赖：

```bash
python -m pip install -e ".[dev]"
```

如果服务器还没有安装合适的 PyTorch/CUDA，请先按服务器显卡驱动和 CUDA 版本安装对应的 PyTorch，再执行上面的项目安装命令。`pip install -e` 可能生成 `adv_lib.egg-info/`，这是本地构建产物，不需要提交到仓库。

### 2. 配置资源路径

项目现在不再依赖某台机器上的固定 `/home/...` 路径。默认情况下，系统会使用项目内目录：

| 变量 | 默认值 | 用途 |
|---|---|---|
| `ATTACK_SYSTEM_UPLOAD_ROOT` | `uploaded_checkpoints` | 前端上传 checkpoint 后的保存目录 |
| `ATTACK_SYSTEM_MODEL_ROOT` | `model_assets` | 内置模型 checkpoint 根目录 |
| `ATTACK_SYSTEM_MODEL_DATA_ROOT` | `dataset_assets` | ML-GCN 的 `adj`、`word_vec` 等模型辅助资源根目录 |
| `ATTACK_SYSTEM_DATASET_ROOT` | `dataset_assets` | 数据集根目录 |
| `ATTACK_SYSTEM_RESOURCE_CATALOG` | 未启用 | 可选 JSON 配置，用于覆盖模型/数据集内部目录结构 |

最简单的部署方式是把资源按默认结构放进项目目录：

```text
attack_system/
├─ model_assets/
│  ├─ mlgcn/voc2007/model_best.pth.tar
│  └─ mlliw/voc2007/model_best.pth.tar
└─ dataset_assets/
   ├─ voc2007/
   ├─ voc2012/
   ├─ nuswide/
   └─ coco/
```

如果服务器上资源目录在别处，可以设置环境变量。PowerShell 示例：

```powershell
$env:ATTACK_SYSTEM_MODEL_ROOT="D:\server_assets\models"
$env:ATTACK_SYSTEM_MODEL_DATA_ROOT="D:\server_assets\model_data"
$env:ATTACK_SYSTEM_DATASET_ROOT="D:\server_assets\datasets"
$env:ATTACK_SYSTEM_UPLOAD_ROOT="D:\server_assets\uploaded_checkpoints"
```

Linux 示例：

```bash
export ATTACK_SYSTEM_MODEL_ROOT=/data/attack_system/models
export ATTACK_SYSTEM_MODEL_DATA_ROOT=/data/attack_system/model_data
export ATTACK_SYSTEM_DATASET_ROOT=/data/attack_system/datasets
export ATTACK_SYSTEM_UPLOAD_ROOT=/data/attack_system/uploaded_checkpoints
```

### 3. 当资源内部结构不一致时，使用 resource catalog

上面的四个环境变量只控制“根目录”。如果你的服务器资源结构和项目默认结构不一样，例如：

```text
/data/checkpoints/mlgcn-voc2007-best.pth.tar
/data/graphs/voc2007-adj.pkl
/data/vectors/voc2007-glove.pkl
/datasets/VOC2007/JPEGImages/
/datasets/VOC2007/labels/test.csv
```

这种情况不要继续增加很多环境变量，建议使用 `resource_catalog.json`：

```powershell
Copy-Item resource_catalog.example.json resource_catalog.json
$env:ATTACK_SYSTEM_RESOURCE_CATALOG="resource_catalog.json"
```

Linux：

```bash
cp resource_catalog.example.json resource_catalog.json
export ATTACK_SYSTEM_RESOURCE_CATALOG=/path/to/resource_catalog.json
```

然后把 `resource_catalog.json` 改成服务器真实路径。例如 ML-GCN 的资源可以这样写：

```json
{
  "models": {
    "mlgcn": {
      "voc2007": {
        "num_classes": 20,
        "checkpoint": "/data/checkpoints/mlgcn-voc2007-best.pth.tar",
        "adj": "/data/graphs/voc2007-adj.pkl",
        "word_vec": "/data/vectors/voc2007-glove.pkl"
      }
    }
  }
}
```

VOC 数据集如果不是默认的 `files/JPEGImages` 和 `classification_test.csv`，可以这样配置：

```json
{
  "datasets": {
    "voc2007": {
      "type": "voc",
      "num_classes": 20,
      "root": "/datasets/VOC2007",
      "default_split": "test",
      "images_dir": "JPEGImages",
      "annotation_csv": "labels/{split}.csv",
      "labels_dir_candidates": []
    }
  }
}
```

说明：

- `${ATTACK_SYSTEM_MODEL_ROOT}` 这类写法会自动展开环境变量。
- 相对路径会相对于当前 dataset 的 `root` 或 catalog 文件所在目录解析。
- `resource_catalog.json` 已被 `.gitignore` 忽略，真实服务器路径不会被误提交。
- `resource_catalog.example.json` 是可提交的模板。

### 4. 启动后端和前端

从真实项目根目录启动：

```bash
cd /path/to/attack_system/attack_system
uvicorn api:app --host 0.0.0.0 --port 8000
```

Windows PowerShell 示例：

```powershell
cd D:\codes\attack_system\attack_system
D:/anaconda3/envs/RAG/python.exe -m uvicorn api:app --host 0.0.0.0 --port 8000
```

启动后访问：

```text
http://服务器IP:8000/
```

如果只是本机调试：

```text
http://127.0.0.1:8000/
```

开发时需要自动重载可以加 `--reload`：

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. 验证安装

运行测试：

```bash
python -m pytest
```

只检查前端脚本语法：

```powershell
$html = Get-Content -Raw -Encoding UTF8 web\index_app.html
$matches = [regex]::Matches($html, '<script>([\s\S]*?)</script>')
$matches[$matches.Count - 1].Groups[1].Value | node --check -
```

## 常见问题

### 页面可以打开，但任务报缺少 checkpoint

说明模型路径解析到了某个位置，但该位置没有对应文件。检查：

- `ATTACK_SYSTEM_MODEL_ROOT` 是否指向正确目录。
- `resource_catalog.json` 里的 `checkpoint` 路径是否真实存在。
- ML-GCN 还需要同时提供 `adj` 和 `word_vec`。

### 数据集路径明明存在，但仍报缺少图片或标注

默认数据集目录结构是固定约定。如果你的目录不一致，请用 `resource_catalog.json` 配置：

- VOC: `images_dir`、`annotation_csv`、`labels_dir_candidates`
- NUS-WIDE: `images_dir`、`annotation_csv`
- COCO: `images_dir`、`adv_images_dir`、`annotation_json`、`category_json`

### `.env.example` 会自动生效吗？

不会。它只是模板。你需要在 shell、systemd、Docker、conda activate 脚本或其他部署脚本里显式设置环境变量。

### 前端依赖外网吗？

当前前端通过 CDN 加载 Vue 和 ECharts。如果部署环境无法访问外网，需要后续把这些前端依赖改成本地静态文件。

