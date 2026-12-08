# LLM Project Guide: attack_system

这份文档只服务一个目标：让后续大模型快速判断“该读哪里、该改哪里、哪些文件不要误改”。

## 1. 快速结论

- 仓库根目录是 `d:\codes\attack_system`，真正的 Python 项目根目录是 `d:\codes\attack_system\attack_system`。
- Web 后端入口是 [`attack_system/api.py`](/d:/codes/attack_system/attack_system/api.py)。
- 当前主前端是 [`attack_system/web/index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html)，旧版 `attack_system/web/index.html` 已删除。
- `adv_lib.AttackEngine` 实际导出自 [`attack_system/adv_lib/engine/attack_engine_v2.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/attack_engine_v2.py)，旧版 `attack_system/adv_lib/engine/attack_engine.py` 已删除。
- 当前任务系统是内存任务池 + `FastAPI BackgroundTasks` + WebSocket 推流，没有数据库、消息队列或持久化任务中心。
- [`attack_system/系统结构设计.md`](/d:/codes/attack_system/attack_system/系统结构设计.md)、[`attack_system/第一阶段.md`](/d:/codes/attack_system/attack_system/第一阶段.md)、[`attack_system/第二阶段.md`](/d:/codes/attack_system/attack_system/第二阶段.md) 是早期设计/阶段文档，不能替代当前实现说明。
- 仓库外层 [`black_adversarial_attack/`](/d:/codes/attack_system/black_adversarial_attack) 是黑盒攻击参考代码；其中 Boundary Attack、GeoDA、HSJA、MLAE-SBA、MLAE-SQ、MLAE-ZOO、QEBA、SurFree 的系统内适配版本已接入 `adv_lib`、`/api/config` 和主前端。

## 2. 当前能力

- 定位：多标签分类与排序场景的对抗攻击系统。
- 技术栈：Python 3.10+、PyTorch、FastAPI、Pydantic、pytest、Vue3 CDN、ECharts CDN。
- 算法：`fgsm`、`ifgsm`、`mifgsm`、`pgd`、`ml_cw`、`ml_deepfool`、`ml_jsma`、`ml_rank1`、`ml_rank2`、`boundary_attack`、`geoda`、`hsja`、`mlae_sba`、`mlae_sq`、`mlae_zoo`、`qeba`、`surfree`。
- 问题类型：`ml_rank1`、`ml_rank2` 是排序问题攻击，其余当前算法按分类问题处理。
- 模型：`mlgcn`、`mlliw`。
- 数据集：`voc2007`、`voc2012`、`nuswide`、`coco`。
- Web UI：标题为“多标签攻击测试平台”，支持中英文切换、可翻译文件选择、攻击算法弹窗、叠加筛选、筛选标签删除、参数配置与任务控制分区。
- 攻击目标策略：当前主前端暴露 `untargeted`、`hide_all`、`show_all`；`single_hide_random`、`single_add_random` 后端未实现，主前端不应作为可选项暴露。
- 未实现能力：任务持久化、分布式调度、数据库、自动下载模型资源、用户自定义模型结构上传。当前黑盒攻击已接入 Boundary Attack、GeoDA、HSJA、MLAE-SBA、MLAE-SQ、MLAE-ZOO、QEBA、SurFree，仍属于单进程同步执行。

运行方式：

```powershell
cd d:\codes\attack_system\attack_system
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

## 3. 目录地图

```text
d:\codes\attack_system
├── LLM_PROJECT_GUIDE.md
├── black_adversarial_attack/      # 黑盒攻击参考源码，不直接接入；主系统使用 adv_lib 内的适配版
└── attack_system/                # 实际项目根目录
    ├── api.py                    # FastAPI 后端入口
    ├── web/index_app.html        # 当前主前端
    ├── adv_lib/
    │   ├── schemas/              # AttackRequest / AttackResult
    │   ├── engine/               # AttackEngine、Reporter、Evaluator、Context
    │   ├── core/                 # 常量、异常、错误映射
    │   └── library/
    │       ├── attacks/          # 攻击算法、基类、注册表
    │       ├── models/           # 模型配置与 Catalog provider
    │       ├── datasets/         # 数据集配置与 Catalog provider
    │       ├── providers/        # Provider 抽象与 dummy 实现
    │       └── utils/            # loss、projection、metrics、seed
    ├── tests/                    # pytest 测试
    ├── examples/                 # 命令行示例
    ├── model_assets/             # 模型资源目录约定
    └── dataset_assets/           # 数据集资源目录约定
```

## 4. 主调用链

纯库模式：

```text
AttackRequest
  -> adv_lib.AttackEngine.run()
  -> ModelProvider / DatasetProvider
  -> create_attack()
  -> attack.run()
  -> SuccessEvaluator.evaluate()
  -> AttackResult
```

Web 模式：

```text
web/index_app.html
  -> GET /api/config
  -> POST /api/attack
  -> BackgroundTasks 调用 _run_attack_task()
  -> AttackEngine.run()
  -> TASK_STORE 更新状态
  -> WebSocketReporter 推送 /api/ws/tasks/{task_id}
  -> 前端轮询 GET /api/tasks/{task_id}
```

## 5. 关键文件速查

| 文件 | 作用 | 常见修改场景 |
|---|---|---|
| [`attack_system/api.py`](/d:/codes/attack_system/attack_system/api.py) | Web API、任务 payload、任务状态、上传、取消、WebSocket | 改接口字段、任务状态、上传 checkpoint、`/api/config` |
| [`attack_system/adv_lib/__init__.py`](/d:/codes/attack_system/attack_system/adv_lib/__init__.py) | 包级导出，懒加载 `AttackEngine` | 确认外部导入指向哪个实现 |
| [`attack_system/adv_lib/schemas/attack_request.py`](/d:/codes/attack_system/attack_system/adv_lib/schemas/attack_request.py) | 统一攻击输入，`extra_params` 是扩展入口 | 新增通用攻击参数或校验 |
| [`attack_system/adv_lib/schemas/attack_result.py`](/d:/codes/attack_system/attack_system/adv_lib/schemas/attack_result.py) | 统一攻击输出，含摘要序列化 | 改 API 轮询结果或前端展示数据 |
| [`attack_system/adv_lib/engine/attack_engine_v2.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/attack_engine_v2.py) | 当前真实引擎，多 batch、取消、汇总、预览图、进度 | 改执行流程、全局指标、批次汇总 |
| [`attack_system/adv_lib/engine/reporter.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/reporter.py) | 日志、指标、图片、WebSocket 事件桥接 | 改实时推送、曲线、图片事件 |
| [`attack_system/adv_lib/engine/evaluator.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/evaluator.py) | 默认成功判定 | 改攻击成功率定义 |
| [`attack_system/adv_lib/library/attacks/registry.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/registry.py) | 攻击注册、创建、前端元数据 | 新增算法、算法分类、筛选元数据 |
| [`attack_system/adv_lib/library/attacks/black_box_decision.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/black_box_decision.py) | Boundary Attack、GeoDA、HSJA 的系统内等价适配，原参考算法流程保留 | 改设备适配、输入输出转换、API 参数透传、保存副作用 |
| [`attack_system/adv_lib/library/attacks/black_box_additional.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/black_box_additional.py) | MLAE-SBA、MLAE-SQ、MLAE-ZOO、QEBA、SurFree 的系统内适配 | 改新增黑盒攻击的设备适配、目标语义、参数透传、查询预算 |
| [`attack_system/adv_lib/library/attacks/base.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/base.py) | `BaseAttack` / `GradientAttack` 公共逻辑 | 改所有攻击共享行为 |
| [`attack_system/adv_lib/library/attacks/__init__.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/__init__.py) | 通过导入副作用完成攻击注册 | 新增攻击文件后补 import |
| [`attack_system/adv_lib/library/models/config.py`](/d:/codes/attack_system/attack_system/adv_lib/library/models/config.py) | 模型、数据集组合、类别数、默认资源路径 | 新增模型变体或改资源路径 |
| [`attack_system/adv_lib/library/models/catalog_provider.py`](/d:/codes/attack_system/attack_system/adv_lib/library/models/catalog_provider.py) | 解析并加载模型，支持上传 checkpoint 覆盖内置权重 | 改模型加载或 checkpoint 优先级 |
| [`attack_system/adv_lib/library/datasets/config.py`](/d:/codes/attack_system/attack_system/adv_lib/library/datasets/config.py) | 数据集目录和默认 split 配置 | 新增或调整数据集配置 |
| [`attack_system/adv_lib/library/datasets/catalog_provider.py`](/d:/codes/attack_system/attack_system/adv_lib/library/datasets/catalog_provider.py) | DataLoader、resize、normalize、抽样、batch 拼装 | 改数据读取、预处理、`sample_count` |
| [`attack_system/web/index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html) | 当前主前端，Vue3 + ECharts 单文件页面 | 改页面、双语、算法弹窗、任务控制、图表 |

## 6. 关键数据契约

- `AttackRequest` 是统一输入，常见链路是“前端表单 -> `AttackTaskPayload` -> `AttackRequest` -> `AttackEngine` -> `attack.run()`”。
- `AttackResult` 是统一输出，常见链路是“`AttackResult` -> `to_summary_dict()` -> `TASK_STORE` -> 轮询/WebSocket -> 前端展示”。
- 攻击算法元数据来自“攻击类 `parameter_schema` + `registry.py` 中 `problem_type` / `supported_target_strategies` -> `get_attacks_metadata()` -> `GET /api/config` -> 前端动态参数、算法筛选、攻击策略下拉”。
- Web 主流程直接实例化 `CatalogModelProvider()` 和 `CatalogDatasetProvider()`，不是通过 provider 注册表动态选择。
- 攻击注册依赖 [`attack_system/adv_lib/library/attacks/__init__.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/__init__.py) 的导入副作用。
- 前端国际化集中在 [`attack_system/web/index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html) 的 `I18N_MESSAGES`，语言保存在 `localStorage`。

## 7. 常见修改路径

| 需求 | 优先修改 |
|---|---|
| 新增攻击算法 | 新增 `adv_lib/library/attacks/*.py`，改 [`attacks/__init__.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/__init__.py)，必要时改 [`registry.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/registry.py)，补 `tests/test_registry.py` / `tests/test_engine.py` / `tests/test_attacks.py` |
| 修改黑盒攻击 | 优先看 [`black_box_decision.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/black_box_decision.py)、[`registry.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/registry.py)、[`api.py`](/d:/codes/attack_system/attack_system/api.py)、[`index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html) |
| 新攻击是排序问题 | 在 [`registry.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/registry.py) 的 `ATTACK_PROBLEM_TYPES` 标为 `ranking` |
| 攻击支持的目标策略不同 | 调整 [`registry.py`](/d:/codes/attack_system/attack_system/adv_lib/library/attacks/registry.py) 的 `supported_target_strategies` 解析逻辑 |
| 给现有攻击新增参数 | 攻击实现文件、[`api.py`](/d:/codes/attack_system/attack_system/api.py) 的 `AttackTaskPayload` 和 `_run_attack_task()`、[`index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html)、相关测试 |
| 修改算法选择弹窗或双语 | [`index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html)；重点看 `I18N_MESSAGES`、`normalizedAttacks`、`attackFilterGroups`、`filteredAttacks`、`activeFilterChips`、`targetModeOptions` |
| 修改成功判定 | [`evaluator.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/evaluator.py)，必要时同步 `AttackRequest` 和 `AttackEngine` |
| 修改实时指标、进度、图片推送 | [`reporter.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/reporter.py)、[`attack_engine_v2.py`](/d:/codes/attack_system/attack_system/adv_lib/engine/attack_engine_v2.py)、[`api.py`](/d:/codes/attack_system/attack_system/api.py)、[`index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html) |
| 修改 API 返回结构 | [`attack_result.py`](/d:/codes/attack_system/attack_system/adv_lib/schemas/attack_result.py)、[`api.py`](/d:/codes/attack_system/attack_system/api.py)、[`index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html)、[`test_api.py`](/d:/codes/attack_system/attack_system/tests/test_api.py) |
| 新增模型 | [`models/config.py`](/d:/codes/attack_system/attack_system/adv_lib/library/models/config.py)、[`models/catalog_provider.py`](/d:/codes/attack_system/attack_system/adv_lib/library/models/catalog_provider.py)、新模型 adapter、`/api/config`、`tests/test_model_catalog.py` |
| 新增数据集 | [`datasets/config.py`](/d:/codes/attack_system/attack_system/adv_lib/library/datasets/config.py)、[`datasets/catalog_provider.py`](/d:/codes/attack_system/attack_system/adv_lib/library/datasets/catalog_provider.py)、新数据集 adapter、`tests/test_dataset_catalog.py` |
| 修改上传 checkpoint | [`api.py`](/d:/codes/attack_system/attack_system/api.py) 的 `/api/upload-checkpoint`、`ATTACK_SYSTEM_UPLOAD_ROOT`、[`models/catalog_provider.py`](/d:/codes/attack_system/attack_system/adv_lib/library/models/catalog_provider.py) |

## 8. 当前容易踩坑的点

- 旧页面/备用页面 `attack_system/web/index.html` 已删除，近期 UI 改动优先看 [`attack_system/web/index_app.html`](/d:/codes/attack_system/attack_system/web/index_app.html)。
- 当前已接入 `boundary_attack`、`geoda`、`hsja`、`mlae_sba`、`mlae_sq`、`mlae_zoo`、`qeba`、`surfree` 八个黑盒算法；算法弹窗选择“黑盒”应显示这些项。
- 系统内 `hsja`、`geoda` 的 `untargeted` 判定已调整为“任意标签预测不同于干净样本预测即成功”；参考源码中的 HSJA 无目标分支原本偏向全零标签，GeoDA 原本只接收目标标签向量。
- 黑盒原始参考文件保留在 `black_adversarial_attack/` 下，不直接修改；主系统使用 `black_box_decision.py` 中的等价适配版本。允许改设备、路径、batch、logits/probability 转换和保存副作用，不应改 Boundary 的 epsilon/delta 循环、HSJA 的初始化/二分/梯度估计/步长搜索、GeoDA 的 DCT 子空间/查询分配/边界推进逻辑。
- `ml_rank1` 和 `ml_rank2` 是排序问题攻击，不适合简单按普通分类攻击理解。
- `hide_all` 和 `show_all` 已实现；随机隐藏/增加单个标签策略未实现。
- `api.py` 中模型展示列表当前是手写的 `ML-GCN` / `ML-LIW`，不是完全自动发现。
- 任务状态在内存字典中，服务重启会丢失，也不支持多进程共享。
- 默认资源路径受 `ATTACK_SYSTEM_MODEL_ROOT`、`ATTACK_SYSTEM_MODEL_DATA_ROOT`、`ATTACK_SYSTEM_DATASET_ROOT`、`ATTACK_SYSTEM_UPLOAD_ROOT` 影响；非默认机器通常要显式设置。
- 早期文档提到的 Redis、Celery、PostgreSQL、MinIO、历史实验管理等能力目前未落地到主流程。

## 9. 测试与验证

- API、任务状态、取消、上传：[`attack_system/tests/test_api.py`](/d:/codes/attack_system/attack_system/tests/test_api.py)
- 引擎、多 batch、取消、targeted 约束：[`attack_system/tests/test_engine.py`](/d:/codes/attack_system/attack_system/tests/test_engine.py)
- 攻击扰动预算：[`attack_system/tests/test_attacks.py`](/d:/codes/attack_system/attack_system/tests/test_attacks.py)
- 攻击注册：[`attack_system/tests/test_registry.py`](/d:/codes/attack_system/attack_system/tests/test_registry.py)
- 模型/数据集 catalog：`tests/test_model_catalog.py`、`tests/test_dataset_catalog.py`

常用检查：

```powershell
cd d:\codes\attack_system\attack_system
python -m pytest
```

前端脚本语法可用下面方式检查：

```powershell
$html = Get-Content -Raw -Encoding UTF8 web\index_app.html
$matches = [regex]::Matches($html, '<script>([\s\S]*?)</script>')
$matches[$matches.Count - 1].Groups[1].Value | node --check -
```

## 10. 推荐工作顺序

1. 判断需求属于攻击算法、引擎、provider、API、前端还是测试。
2. 确认主线是否经过 `api.py -> AttackEngine(v2)`，不要误改旧文件。
3. 新增字段时检查是否要贯穿“前端 -> API payload -> AttackRequest -> attack.run() -> AttackResult -> 前端展示”。
4. 新增攻击时检查“实现文件 + 注册 + `__init__` 导入 + 元数据 + 测试”；黑盒攻击还要检查 API payload 和前端动态参数是否透传到 `extra_params`。
5. 改前端时同步检查 `I18N_MESSAGES`，避免中英文页面不一致。

一句话总结：

> 这是一个以 `AttackRequest/AttackResult` 为协议、以 `AttackEngine(v2)` 为调度核心、以 attack/provider/reporter 为扩展点、以 FastAPI + 单文件 Vue 前端为交互层，并已包含白盒与决策式黑盒攻击的多标签对抗攻击系统。
