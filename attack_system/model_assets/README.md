# model_assets

第二阶段模型资源目录。

- `CatalogModelProvider` 默认会从这里解析内置 checkpoint 和辅助文件。
- `examples/run_builtin_mlgcn.py` 与 `examples/run_builtin_mlliw.py` 首次运行时会在这里生成本地 smoke 资源。
- 这些 smoke 资源仅用于联调和回归验证，不是训练得到的正式模型文件。
- `model_assets/README.md` 会保留在仓库中；其余生成文件默认应被 `.gitignore` 忽略，不提交到远端仓库。
- 如果服务器上的模型文件不是默认目录结构，可以复制 `resource_catalog.example.json`
  为 `resource_catalog.json`，并通过 `ATTACK_SYSTEM_RESOURCE_CATALOG` 指向它。
