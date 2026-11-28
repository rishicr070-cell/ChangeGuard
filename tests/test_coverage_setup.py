"""Coverage setup preserves target dependencies and honors process deadlines."""

import pytest

from changeguard import coverage_collector as collector
from changeguard.utils import ChangeGuardError


def test_coverage_setup_uses_custom_dependencies_and_bounded_processes(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("# fixture", encoding="utf-8")
    calls = []

    def execute(args, cwd, timeout, log):
        calls.append((args, timeout))
        return {"exit_code": 0, "timed_out": False, "log_tail": ""}

    monkeypatch.setattr(collector, "execute_process", execute)
    monkeypatch.setattr(collector, "discover", lambda path: (["source.py"], ["tests/test_source.py"]))
    monkeypatch.setattr(collector, "_run_with_coverage", lambda *args: ({}, {}, {}))
    collector._collect_checked_out_coverage(tmp_path, "a" * 40, "-m pytest", 17, True, tmp_path, "-m pip install custom-dependency")
    assert len(calls) == 4
    assert all(timeout == 17 for _, timeout in calls)
    assert calls[2][0][-1] == "custom-dependency"
    assert "--no-deps" in calls[3][0]


def test_coverage_setup_timeout_prevents_further_installation(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "discover", lambda path: (["source.py"], ["tests/test_source.py"]))
    calls = []

    def execute(args, *remaining):
        calls.append(args)
        return {"exit_code": -1, "timed_out": True, "log_tail": "setup exceeded deadline"}

    monkeypatch.setattr(collector, "execute_process", execute)
    with pytest.raises(ChangeGuardError, match="timed out"):
        collector._collect_checked_out_coverage(tmp_path, "a" * 40, "-m pytest", 1, True, tmp_path)
    assert len(calls) == 1
