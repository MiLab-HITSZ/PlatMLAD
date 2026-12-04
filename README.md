# 多标签对抗鲁棒性测评平台 - PlatMLAD v0.1

PlatMLAD 是一个针对多标签图像分类模型的鲁棒性测评平台。它通过浏览器提供统一的算法配置、任务提交、实时监控与结果可视化能力，将白盒梯度攻击、黑盒查询攻击、完全黑盒攻击及对抗防御训练纳入同一框架，并以注册表机制与资源目录化配置保证算法可扩展、数据集与模型可灵活接入。平台采用表现层—业务逻辑层—数据持久层的三层架构，后端以 FastAPI 提供 REST API 与 WebSocket 服务、以攻击/防御引擎统一调度任务，前端基于 Vue3 与 ECharts 实现秒级指标推送与图表展示，使研究人员能够便捷、稳定、可复现地开展多标签模型的对抗鲁棒性测评与攻防算法对比。

## 攻防方法一览

### 白盒攻击（9 种）

| 方法 | 多标签出处 | 原始方法 |
|---|---|---|
| ML-FGSM | [1] | FGSM [10] |
| ML-BIM | [2] | BIM [11] |
| ML-MIM | [2] | MIM [12] |
| ML-PGD | [2] | PGD [13] |
| ML-CW | [1] | C&W [14] |
| ML-DeepFool | [1] | DeepFool [15] |
| ML-JSMA | [2] | JSMA [16] |
| ML-Rank1 / ML-Rank2 | [1] | — |
| MLA-LP | [3] | — |

### 黑盒攻击（8 种）

| 方法 | 多标签出处 | 原始方法 |
|---|---|---|
| ML-ZOO | [4] | ZOO [17] |
| ML-SA | [4] | Square Attack [18] |
| ML-SBA | [4] | SimBA [19] |
| ML-BA | [5] | Boundary Attack [20] |
| ML-HSJA | [4] | HopSkipJump [21] |
| ML-SurFree | [4] | SurFree [22] |
| ML-GeoDA | [4] | GeoDA [23] |
| ML-QEBA | [4] | QEBA [24] |

### 对抗防御训练（4 种）

| 方法 | 多标签出处 | 原始方法 |
|---|---|---|
| ML-NCEn | [6] | — |
| ML-GPMR | [6] | GPMR [7] |
| ML-GAL | [6] | GAL [8] |
| ML-ADP | [6] | ADP [9] |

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

### 已经写好了 resource_catalog.json，启动后任务仍报“缺少必需资源（checkpoint / adjacency 等）”

`resource_catalog.json` **不会被自动加载**。系统启动时必须通过环境变量显式声明该文件的位置，否则资源路径会回退到项目内默认目录（`model_assets/`、`dataset_assets/`），从而报缺少文件。每次启动服务前都要先 export（新开终端、重启服务后都需要重新声明）：

```bash
# Linux
cd /path/to/attack_system
export ATTACK_SYSTEM_RESOURCE_CATALOG=$PWD/resource_catalog.json
uvicorn api:app --host 0.0.0.0 --port 8000
```

```powershell
# Windows PowerShell
cd D:\path\to\attack_system
$env:ATTACK_SYSTEM_RESOURCE_CATALOG="$PWD\resource_catalog.json"
uvicorn api:app --host 0.0.0.0 --port 8000
```

注意：修改 `resource_catalog.json` 后需要**重启服务**才能生效（配置在进程启动时读取）。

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

## 参考文献

[1] Song Q, Jin H, Huang X, et al. Multi-Label Adversarial Perturbations[C]//Proceedings of the IEEE International Conference on Data Mining (ICDM). 2018: 1242-1247. DOI:10.1109/ICDM.2018.00166.

[2] Chen Z, Luo W, Naseem M L, et al. Comprehensive Comparisons of Gradient-Based Multi-Label Adversarial Attacks[J]. Complex & Intelligent Systems, 2024, 10(5): 6667-6692. DOI:10.1007/s40747-024-01506-z.

[3] Zhou N, Luo W, Lin X, et al. Generating Multi-Label Adversarial Examples by Linear Programming[C]//Proceedings of the International Joint Conference on Neural Networks (IJCNN). 2020: 1-8. DOI:10.1109/IJCNN48605.2020.9206614.

[4] Chen Z, Zhou Q, Liu Y, et al. A Comprehensive Transplanting of Black-Box Adversarial Attacks from Multi-Class to Multi-Label Models[J]. Complex & Intelligent Systems, 2025, 11(4): 201. DOI:10.1007/s40747-025-01805-z.

[5] Kong L, Luo W, Zhang H, et al. Evolutionary Multilabel Adversarial Examples: An Effective Black-Box Attack[J]. IEEE Transactions on Artificial Intelligence, 2023, 4(3): 562-572. DOI:10.1109/TAI.2022.3198629.

[6] Zhang H, Luo W, Chen Z, et al. Multi-Label Adversarial Defense Scheme Based on Negative Correlation Ensemble[C]//Advances in Swarm Intelligence (ICSI 2023), Lecture Notes in Computer Science. Cham: Springer, 2023: 284-294. DOI:10.1007/978-3-031-36625-3_23.

[7] Dabouei A, Soleymani S, Taherkhani F, et al. Exploiting Joint Robustness to Adversarial Perturbations[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2020: 1119-1128. DOI:10.1109/CVPR42600.2020.00120.

[8] Kariyappa S, Qureshi M K. Improving Adversarial Robustness of Ensembles with Diversity Training[EB/OL]. (2019)[2024-06-01]. https://arxiv.org/abs/1901.09981.

[9] Pang T, Xu K, Du C, et al. Improving Adversarial Robustness via Promoting Ensemble Diversity[C]//Proceedings of the 36th International Conference on Machine Learning (ICML). PMLR Vol. 97, 2019: 4970-4979.

[10] Goodfellow I J, Shlens J, Szegedy C. Explaining and Harnessing Adversarial Examples[C]//Proceedings of the International Conference on Learning Representations (ICLR). 2015.

[11] Kurakin A, Goodfellow I J, Bengio S. Adversarial Examples in the Physical World[M]//Artificial Intelligence Safety and Security. Boca Raton, FL: Chapman and Hall/CRC, 2018: 99-112.

[12] Dong Y, Liao F, Pang T, et al. Boosting Adversarial Attacks with Momentum[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2018: 9185-9193.

[13] Madry A, Makelov A, Schmidt L, et al. Towards Deep Learning Models Resistant to Adversarial Attacks[C]//Proceedings of the International Conference on Learning Representations (ICLR). 2018.

[14] Carlini N, Wagner D. Towards Evaluating the Robustness of Neural Networks[C]//Proceedings of the IEEE Symposium on Security and Privacy (S&P). 2017: 39-57.

[15] Moosavi-Dezfooli S M, Fawzi A, Frossard P. DeepFool: A Simple and Accurate Method to Fool Deep Neural Networks[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 2574-2582.

[16] Papernot N, McDaniel P, Jha S, et al. The Limitations of Deep Learning in Adversarial Settings[C]//Proceedings of the IEEE European Symposium on Security and Privacy (EuroS&P). 2016: 372-387.

[17] Chen P Y, Zhang H, Sharma Y, et al. ZOO: Zeroth Order Optimization Based Black-box Attacks to Deep Neural Networks Without Training Substitute Models[C]//Proceedings of the 10th ACM Workshop on Artificial Intelligence and Security (AISec). 2017: 15-26.

[18] Andriushchenko M, Croce F, Flammarion N, et al. Square Attack: A Query-Efficient Black-Box Adversarial Attack via Random Search[C]//Computer Vision – ECCV 2020. Springer, 2020: 484-501.

[19] Guo C, Gardner J R, You Y, et al. Simple Black-box Adversarial Attacks[C]//Proceedings of the 36th International Conference on Machine Learning (ICML). PMLR Vol. 97, 2019: 2484-2493.

[20] Brendel W, Rauber J, Bethge M. Decision-Based Adversarial Attacks: Reliable Attacks Against Black-Box Machine Learning Models[C]//Proceedings of the International Conference on Learning Representations (ICLR). 2018.

[21] Chen J, Jordan M I, Wainwright M J. HopSkipJumpAttack: A Query-Efficient Decision-Based Attack[C]//Proceedings of the IEEE Symposium on Security and Privacy (S&P). 2020: 1277-1294.

[22] Maho T, Furon T, Le Merrer E. SurFree: A Fast Surrogate-Free Black-Box Attack[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2021: 10425-10434.

[23] Rahmati A, Moosavi-Dezfooli S M, Frossard P, et al. GeoDA: A Geometric Framework for Black-Box Adversarial Attacks[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2020: 8443-8452.

[24] Li Y, Li L, Wang L, et al. QEBA: Query-Efficient Boundary-Based Blackbox Attack[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2020: 5950-5959.
