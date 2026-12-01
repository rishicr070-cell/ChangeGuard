"""Deployment and GitHub integration contracts, including real pytest execution."""
import json
import os
import sys
import time
from pathlib import Path

import pytest
from test_pipeline import command, make_repository

from changeguard.cache import SnapshotCache
from changeguard.ci import comparison_commit, summary
from changeguard.ci import main as ci_main
from changeguard.config_manager import CacheConfig, ChangeGuardConfig, load_config
from changeguard.git_snapshot import python_snapshot
from changeguard.test_discovery import discover


def test_config_merges_individual_fields_and_rejects_invalid_values(tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    (home / ".changeguard.yml").write_text("budget:\n  default_budget_seconds: 90\nmodel:\n  calibration_method: platt\n", encoding="utf-8")
    (repo / ".changeguard.yml").write_text("budget:\n  max_budget_seconds: 180\n", encoding="utf-8")
    config = load_config(repo_path=repo)
    assert config.budget.default_budget_seconds == 90
    assert config.budget.max_budget_seconds == 180
    assert config.model.calibration_method == "platt"
    assert ChangeGuardConfig.load(home / ".changeguard.yml").get_effective_config(repo).model.calibration_method == "platt"
    bad = tmp_path / "bad.yml"
    for text in ("budget:\n  max_budget_seconds: -1", "budget:\n  default_budget_seconds: false", "repository:\n  exclude_patterns: surprise", "language: javascript", "cache:\n  enabled: yesplease", "unknown: 1", "telemetry:\n  enabled: true"):
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(bad)
    with pytest.raises(ValueError, match="does not exist"):
        load_config(tmp_path / "missing.yml")


def test_config_discovery_and_immutable_snapshot_agree(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "vendor").mkdir()
    (repo / "vendor/ignored.py").write_text("pass", encoding="utf-8")
    (repo / "checks").mkdir()
    (repo / "checks/spec_math.py").write_text("def test_spec():\n    pass\n", encoding="utf-8")
    (repo / ".changeguard.yml").write_text("repository:\n  test_roots: [checks]\n  test_patterns: [spec_*.py]\n  exclude_patterns: ['**/vendor/**']\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "custom discovery"], repo)
    sources, tests = discover(repo)
    immutable_sources, immutable_tests, graph = python_snapshot(repo, "HEAD")
    assert tests == immutable_tests == ["checks/spec_math.py"]
    assert "vendor/ignored.py" not in sources + immutable_sources
    assert "vendor/ignored.py" not in graph


def test_test_helpers_remain_in_graph_but_are_not_executable_candidates(tmp_path):
    repo = make_repository(tmp_path)
    for name in ("conftest.py", "strategies.py"):
        (repo / "tests" / name).write_text("pass\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "test helpers"], repo)
    sources, tests, graph = python_snapshot(repo, "HEAD")
    assert tests == ["tests/test_maths.py"]
    assert {"tests/conftest.py", "tests/strategies.py"}.issubset(sources)
    assert {"tests/conftest.py", "tests/strategies.py"}.issubset(graph)


def test_cache_enforces_age_size_and_disabled_policy(tmp_path):
    policy = CacheConfig(cache_dir=str(tmp_path / "cache"), max_age_days=1, max_size_gb=100 / 1024**3)
    cache = SnapshotCache(policy, tmp_path)
    cache.put("first", {"value": "x" * 50})
    assert cache.get("first") == {"value": "x" * 50}
    os.utime(cache.path("first"), (time.time() - 200000,) * 2)
    assert cache.get("first") is None
    cache.put("a", {"value": "x" * 50})
    cache.put("b", {"value": "x" * 50})
    assert sum(p.stat().st_size for p in cache.root.glob("*.json")) <= 100
    disabled = SnapshotCache(CacheConfig(enabled=False, cache_dir=str(tmp_path / "disabled")), tmp_path)
    disabled.put("x", {"value": 1})
    assert disabled.get("x") is None and not disabled.root.exists()


def test_base_head_comparison_contains_earlier_commits_without_moving_head(tmp_path):
    repo = make_repository(tmp_path)
    base = command_output(repo, "rev-parse", "HEAD")
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "earlier code change"], repo)
    (repo / "README.txt").write_text("last commit changes only docs", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "documentation"], repo)
    head, actual_base, synthetic = comparison_commit(repo, "HEAD", base)
    assert actual_base == base
    assert command_output(repo, "rev-parse", "HEAD") == head
    assert command_output(repo, "rev-parse", f"{synthetic}^{{tree}}") == command_output(repo, "rev-parse", f"{head}^{{tree}}")
    assert "src/maths.py" in command_output(repo, "diff", "--name-only", f"{synthetic}^", synthetic)


def command_output(repo, *args):
    import subprocess
    return subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=True).stdout.strip()


def test_ci_runs_real_tests_reports_measurements_and_propagates_missed_failure(tmp_path, monkeypatch):
    repo = make_repository(tmp_path)
    base = command_output(repo, "rev-parse", "HEAD")
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    (repo / "tests/test_unrelated.py").write_text("def test_known_failure():\n    assert False\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "fixture change"], repo)
    output = tmp_path / "results"
    step_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(step_output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "step-summary.md"))
    code = ci_main(["--repo", str(repo), "--base", base, "--budget-seconds", "30", "--python", sys.executable, "--compare-full", "--output-dir", str(output)])
    report = json.loads((output / "ci-result.json").read_text(encoding="utf-8"))
    assert code == 1 and report["status"] == "tests_failed"
    assert report["selected_count"] == 1
    assert report["execution"]["comparison"]["regression_recall"] == 0
    assert "Observed failure recall | 0.0%" in (output / "summary.md").read_text(encoding="utf-8")
    assert "selected_count=1" in step_output.read_text(encoding="utf-8")
    assert "Not measured" in summary({})


def test_cli_applies_configured_budget_and_cli_override(tmp_path, capsys):
    from changeguard.cli import main
    repo = make_repository(tmp_path)
    (repo / ".changeguard.yml").write_text("budget:\n  default_budget_seconds: 25\n  max_budget_seconds: 40\ncache:\n  enabled: false\n", encoding="utf-8")
    output = tmp_path / "plan.json"
    assert main(["recommend", "--repo", str(repo), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["budget_seconds"] == 25
    assert main(["recommend", "--repo", str(repo), "--budget-seconds", "30", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["budget_seconds"] == 30
    assert main(["recommend", "--repo", str(repo), "--budget-seconds", "50"]) == 2
    assert "configured minimum/maximum" in capsys.readouterr().out
