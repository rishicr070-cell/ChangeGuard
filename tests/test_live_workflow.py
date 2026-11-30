"""Regressions from observing empty plans and stale workspace settings."""

import sys

from test_pipeline import command, make_repository

from app import web
from app.runtime_identity import source_identity
from changeguard.selector import recommend_tests
from scripts import start_workspace


def test_empty_repository_reports_missing_tests_not_insufficient_budget(tmp_path):
    repo = make_repository(tmp_path)
    command(["git", "rm", "tests/test_maths.py"], repo)
    command(["git", "commit", "-m", "remove test example"], repo)
    (repo / "README.md").write_text("Documentation change", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "update documentation"], repo)
    result = recommend_tests(repo, "HEAD", 300, tmp_path / "missing-models")
    assert not result.selected_tests and result.unselected_count == 0
    assert any("No pytest-style test files" in warning for warning in result.warnings)
    assert any("no Python files" in warning for warning in result.warnings)
    assert any("Model directory does not exist" in warning for warning in result.warnings)


def test_model_directory_migration_only_redirects_a_removed_known_directory(tmp_path, monkeypatch):
    models = tmp_path / "models"
    calibrated = models / "calibrated"
    calibrated.mkdir(parents=True)
    monkeypatch.setattr(web, "MODELS_DIR", models)
    monkeypatch.setattr(web, "DEFAULT_MODELS", calibrated)
    assert web.workspace()["model_directory_redirects"] == {str(models / "phase6-v2"): str(calibrated)}
    (models / "phase6-v2").mkdir()
    assert web.workspace()["model_directory_redirects"] == {}


def test_runtime_identity_changes_when_application_code_changes(tmp_path):
    (tmp_path / "app/static").mkdir(parents=True)
    (tmp_path / "changeguard").mkdir()
    (tmp_path / "pyproject.toml").write_text("# package", encoding="utf-8")
    source = tmp_path / "app/web.py"
    source.write_text("# original", encoding="utf-8")
    original = source_identity(tmp_path)
    source.write_text("# updated", encoding="utf-8")
    assert original != source_identity(tmp_path)


def test_launcher_refuses_to_reuse_an_outdated_server(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["start_workspace.py", "--no-browser"])
    monkeypatch.setattr(start_workspace, "workspace_health", lambda url: {
        "status": "ready", "service": "ChangeGuard Workspace", "runtime_id": "old-code",
        "project_root": str(start_workspace.ROOT),
    })
    assert start_workspace.main() == 1
    assert "older ChangeGuard server" in capsys.readouterr().out


def test_runtime_identity_supports_an_installed_package_without_pyproject(tmp_path):
    (tmp_path / "app/static").mkdir(parents=True)
    (tmp_path / "changeguard").mkdir()
    (tmp_path / "app/web.py").write_text("# installed module", encoding="utf-8")
    assert len(source_identity(tmp_path)) == 64


def test_health_identifies_the_loaded_application():
    payload = web.health()
    assert len(payload["runtime_id"]) == 64
    assert payload["project_root"] == str(web.PROJECT_ROOT)
