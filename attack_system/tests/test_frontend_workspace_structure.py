from pathlib import Path


WEB_PAGE = Path(__file__).resolve().parents[1] / "web" / "index_app.html"


def read_page() -> str:
    return WEB_PAGE.read_text(encoding="utf-8")


def test_attack_and_defense_are_separate_workspaces():
    html = read_page()

    assert 'currentWorkspace: "attack"' in html
    assert "workspaceAttack" in html
    assert "workspaceDefense" in html
    assert 'v-show="currentWorkspace === \'attack\'"' in html
    assert 'v-show="currentWorkspace === \'defense\'"' in html
    assert "switchWorkspace('attack')" in html
    assert "switchWorkspace('defense')" in html
    assert "defenseCheckpointInput" in html


def test_task_controls_are_shared_but_submit_by_active_workspace():
    html = read_page()

    assert "submitActiveWorkspaceTask" in html
    assert "activeSubmitLabel" in html
    assert "workspaceLockedHint" in html
    assert 'currentTab === "defense"' not in html
    assert "currentTab === 'defense'" not in html


def test_attack_only_image_comparison_is_not_shown_in_defense_workspace():
    html = read_page()

    assert 'v-if="currentWorkspace === \'attack\'"' in html
    assert 'v-if="taskType !== \'defense\'"' not in html


def test_defense_workspace_defaults_to_single_process_dataloader_workers():
    html = read_page()

    assert "workers: 0," in html


def test_defense_workspace_exposes_method_specific_regularization_fields():
    html = read_page()

    assert "div_weight" in html
    assert "eq_weight" in html
    assert "proj_weight" in html
    assert "entropy_weight" in html
    assert "det_weight" in html
    assert "mlliwOnlyDefenses" not in html


def test_metric_chart_axis_labels_are_formatted():
    html = read_page()

    assert "formatAxisTick(value)" in html
    assert "formatter: (value) => this.formatAxisTick(value)" in html


def test_checkpoint_copy_describes_optional_warm_start_for_defense_training():
    html = read_page()

    assert "可选：上传" in html
    assert "optional warm-start" in html
