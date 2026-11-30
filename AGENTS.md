# AGENTS.md — OpenCode instruction file

## Project at a glance

- Python 3.10+ multi-label adversarial attack system (PyTorch, FastAPI, single-file Vue3 frontend)
- Real project root: `attack_system/` — all commands must run from that directory
- Full reference: `attack_system/LLM_PROJECT_GUIDE.md` — read it first for architecture, file map, and data contracts

## Commands

```powershell
# Run tests (disables pytest cache by default, repo-local tmp dirs via conftest):
cd attack_system
python -m pytest
python -m pytest tests/test_api.py -k "test_name"

# Run the dev server:
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# Lint-check frontend JS (single-file Vue3 page):
$html = Get-Content -Raw -Encoding UTF8 web\index_app.html
$matches = [regex]::Matches($html, '<script>([\s\S]*?)</script>')
$matches[$matches.Count - 1].Groups[1].Value | node --check -
```

## Critical gotchas

- **Working directory**: Always `attack_system/`. The workspace root `code/` contains no runnable Python.
- **Attack registration via import side effects**: Adding a new attack file requires an import in `adv_lib/library/attacks/__init__.py` (line with `# noqa: F401`).
- **Black-box attacks**: The reference code in `black_adversarial_attack/` is NOT directly used. The system runs adapted versions in `adv_lib/library/attacks/black_box_decision.py` and `black_box_additional.py`.
- **Memory-only task store**: `api.py` uses an in-memory dict (`TASK_STORE`). Server restart loses all task state. No DB, no message queue.
- **env vars** control resource roots: `ATTACK_SYSTEM_MODEL_ROOT`, `ATTACK_SYSTEM_DATASET_ROOT`, `ATTACK_SYSTEM_UPLOAD_ROOT`. Tests may need these set.
- **pytest tmp_path is custom**: `conftest.py` overrides `tmp_path` to use `test_artifacts/tmp/` under the project root, not OS temp. Manual temp file creation should follow the same pattern.
- **AttackEngine import**: `adv_lib.__init__.py` uses lazy `__getattr__`; the real engine is `adv_lib.engine.attack_engine_v2.AttackEngine`. The old `attack_engine.py` no longer exists.
- **Only `untargeted`, `hide_all`, `show_all` are implemented** for attack target strategies. `single_hide_random` and `single_add_random` are defined but unimplemented — do not expose them in the UI.
- **`ml_rank1` / `ml_rank2`** are ranking-problem attacks, not classification attacks. They handle labels differently.
- **Model display list** in `api.py` is hardcoded (`ML-GCN`, `ML-LIW`). Adding a new model requires updating `api.py` too, not just the catalog config.
- **Test artifacts**: `test_artifacts/` contains uploaded checkpoints and cached test fixtures. Gitignored, but needed by tests that use real model/dataset files.
- **No lint/typecheck command configured**. There is no `ruff`, `mypy`, or `black` config in the repo.



# Response Language

- 默认使用简体中文回答用户问题。
- 除非用户明确要求英文，否则所有解释、计划、总结、报错分析都使用中文。
- 代码、命令、配置项、类名、函数名、变量名保持原文，不要强行翻译。
- 技术术语可以保留英文，并在必要时用中文解释。
