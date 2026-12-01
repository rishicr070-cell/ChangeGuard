import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_pipeline import command, make_repository

from changeguard.evaluator import aggregate_comparisons, compare_runs, run_execution
from changeguard.git_analyser import resolve_commit
from changeguard.runner import (
    collect_inventory,
    duration_range,
    junit_outcomes,
    run_plan,
    validate_plan,
)


def test_existing_venv_interpreter_is_not_resolved_outside_environment(tmp_path):
    import os
    import venv

    from changeguard.runner import execution_workspace
    repo = make_repository(tmp_path)
    environment = tmp_path / "existing-venv"
    venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(environment)
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    with execution_workspace(repo, "HEAD", python_executable=executable) as (_, python, _, metadata):
        assert str(python) == str(executable.absolute())
        prefix = subprocess.check_output([str(python), "-c", "import sys; print(sys.prefix)"], text=True).strip()
        assert Path(prefix).resolve() == environment.resolve()
        assert metadata["interpreter"] == str(executable.absolute())


def plan(repo, tests, cost=.01, budget=10.):
    return {"commit_sha": resolve_commit(repo), "budget_seconds": budget,
        "selected_tests": [{"test_file": test, "risk_score": .9, "estimated_duration": cost,
                            "is_direct_candidate": True} for test in tests]}


def test_real_selected_full_comparison_finds_missed_assertion_failure(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "tests/test_regression.py").write_text("def test_regression():\n    assert 1 == 2\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "regression fixture"], repo)
    output = tmp_path / "report.json"
    report = run_execution(repo, "HEAD", plan(repo, ["tests/test_maths.py"]), output,
        compare_full=True, python_executable=Path(sys.executable), full_timeout=30)
    assert report["comparison"]["comparison_valid"]
    assert report["comparison"]["regression_recall"] == 0.
    assert len(report["comparison"]["missed_regression_failures"]) == 1
    assert report["comparison"]["test_reduction"] == .5
    assert report["selected_run"]["wall_time_seconds"] > 0
    assert output.exists() and output.with_suffix(".html").exists()
    detected = run_execution(repo, "HEAD", plan(repo, ["tests/test_regression.py"]), tmp_path / "detected.json",
        compare_full=True, python_executable=Path(sys.executable), full_timeout=30)
    assert detected["comparison"]["regression_recall"] == 1.
    assert aggregate_comparisons([report])["faulty_change_recall"] == 0.
    assert aggregate_comparisons([detected])["faulty_change_recall"] == 1.
    with pytest.raises(ValueError, match="one report"):
        aggregate_comparisons([report, detected])


def test_deadline_terminates_slow_pytest_without_fabricating_failure(tmp_path):
    (tmp_path / "test_slow.py").write_text("import time\ndef test_slow():\n    time.sleep(5)\n", encoding="utf-8")
    records = [{"test_file": "test_slow.py", "risk_score": .9, "estimated_duration": .01}]
    report = run_plan(tmp_path, Path(sys.executable), tmp_path, records, .4)
    assert report["stop_reason"] == "deadline_terminated_active_test"
    assert report["executions"][0]["timed_out"]
    assert report["outcomes"] == {}
    assert report["wall_time_seconds"] < 4.


def test_adaptive_runner_skips_tests_after_observed_slowdown(monkeypatch, tmp_path):
    from changeguard import runner
    clock = [0.]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    def execute(args, cwd, timeout, log, env=None):
        clock[0] += 2.
        junit = next(str(arg).split("=", 1)[1] for arg in args if str(arg).startswith("--junitxml="))
        Path(junit).write_text('<testsuite><testcase classname="test" name="one" time="2"/></testsuite>', encoding="utf-8")
        return {"exit_code": 0, "timed_out": False, "wall_time_seconds": 2., "log_tail": ""}
    monkeypatch.setattr(runner, "execute_process", execute)
    records = [{"test_file": f"test_{i}.py", "risk_score": .9, "estimated_duration": .2,
                "duration_source": "historical_outcomes"} for i in range(2)]
    result = run_plan(tmp_path, Path(sys.executable), tmp_path, records, 3.)
    assert len(result["executions"]) == 1
    assert result["duration_scale_final"] == 10.
    assert result["unstarted_tests"] == ["test_1.py"]


def test_startup_overhead_does_not_amplify_other_test_bodies(monkeypatch, tmp_path):
    from changeguard import runner
    clock = [0.]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    def execute(args, cwd, timeout, log, env=None):
        body = .01 if args[-1] == "test_small.py" else 2.
        wall = body + 1.5
        clock[0] += wall
        junit = next(str(arg).split("=", 1)[1] for arg in args if str(arg).startswith("--junitxml="))
        Path(junit).write_text(f'<testsuite><testcase classname="{args[-1]}" name="one" time="{body}"/></testsuite>', encoding="utf-8")
        return {"exit_code": 0, "timed_out": False, "wall_time_seconds": wall, "log_tail": ""}
    monkeypatch.setattr(runner, "execute_process", execute)
    records = [{"test_file": name, "risk_score": .9, "estimated_duration": cost,
                "duration_source": "historical_outcomes"} for name, cost in [("test_small.py", .01), ("test_changed.py", 2.)]]
    result = run_plan(tmp_path, Path(sys.executable), tmp_path, records, 120.)
    assert result["stop_reason"] == "plan_completed"
    assert len(result["executions"]) == 2
    assert result["duration_scale_final"] == 1.
    assert result["observed_process_overhead_seconds"] == pytest.approx(1.5)


def test_inventory_respects_marker_deselection_without_running_tests(tmp_path):
    (tmp_path / "pytest.ini").write_text('[pytest]\naddopts = -m "not optin"\nmarkers = optin: optional tests\n', encoding="utf-8")
    (tmp_path / "test_active.py").write_text('def test_active():\n    raise AssertionError("collection must not execute this")\n', encoding="utf-8")
    (tmp_path / "test_optin.py").write_text('import pytest\n@pytest.mark.optin\ndef test_optin():\n    pass\n', encoding="utf-8")
    (tmp_path / "helpers.py").write_text('pass\n', encoding="utf-8")
    inventory = collect_inventory(tmp_path, Path(sys.executable), tmp_path, "-m pytest", 30)
    assert inventory["files"] == ["test_active.py"]
    assert inventory["case_count"] == 1


def test_positional_pytest_scope_cannot_expand_approved_plan(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "tests/test_unapproved.py").write_text("def test_unapproved():\n    assert False\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "unapproved failure"], repo)
    report = run_execution(repo, "HEAD", plan(repo, ["tests/test_maths.py"]), tmp_path / "scoped.json",
        test_command="-m pytest tests", compare_full=True, python_executable=Path(sys.executable))
    assert report["selected_run"]["stop_reason"] == "plan_completed"
    assert len(report["selected_run"]["outcomes"]) == 1
    assert all(item["outcome"] == "passed" for item in report["selected_run"]["outcomes"].values())
    assert report["comparison"]["full_failing_test_count"] == 1
    assert report["comparison"]["regression_recall"] == 0


def test_plan_with_only_deselected_files_reports_no_runnable_tests(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "pytest.ini").write_text('[pytest]\naddopts = -m "not optin"\nmarkers = optin: optional tests\n', encoding="utf-8")
    (repo / "tests/test_optin.py").write_text('import pytest\n@pytest.mark.optin\ndef test_optin():\n    assert False\n', encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "opt-in test"], repo)
    report = run_execution(repo, "HEAD", plan(repo, ["tests/test_optin.py"]), tmp_path / "excluded.json",
                           python_executable=Path(sys.executable))
    assert report["excluded_plan_files"] == ["tests/test_optin.py"]
    assert report["selected_run"]["stop_reason"] == "no_runnable_tests_collected"
    assert report["selected_run"]["outcomes"] == {}
    assert report["selected_run"]["executions"] == []


def test_incomplete_full_suite_does_not_claim_recall_or_savings():
    full = {"valid_completed_run": False, "outcomes": {}, "wall_time_seconds": 1}
    selected = {"outcomes": {}, "wall_time_seconds": .5}
    result = compare_runs(selected, full)
    assert result["regression_recall"] is None
    assert result["time_saved_seconds"] is None


def test_plan_rejects_moved_revision_phantom_tests_and_duplicate_files(tmp_path):
    repo = make_repository(tmp_path)
    recommendation = plan(repo, ["tests/test_maths.py"])
    command(["git", "commit", "--allow-empty", "-m", "new revision"], repo)
    with pytest.raises(ValueError, match="revision"):
        validate_plan(repo, "HEAD", recommendation)
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        validate_plan(repo, "HEAD", plan(repo, ["tests/not_real.py"]))
    with pytest.raises(ValueError, match="Unknown or duplicate"):
        validate_plan(repo, "HEAD", plan(repo, ["tests/test_maths.py"]*2))


def test_skips_are_not_passes_and_ranges_use_prior_samples(tmp_path):
    xml = tmp_path / "junit.xml"
    xml.write_text('<testsuite><testcase classname="a" name="skipped"><skipped/></testcase></testsuite>', encoding="utf-8")
    assert junit_outcomes(xml)["a::skipped"]["outcome"] == "skipped"
    estimate = duration_range([1., 2., 10.], 3.)
    assert estimate["median"] == 2.
    assert estimate["p95"] > estimate["median"]
    assert duration_range([], 20.)["source"] == "explicit_estimate"


def test_cli_preserves_selected_failure_exit_code_and_report(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "tests/test_maths.py").write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "failing fixture"], repo)
    recommendation = tmp_path / "plan.json"
    recommendation.write_text(json.dumps(plan(repo, ["tests/test_maths.py"])), encoding="utf-8")
    output = tmp_path / "execution.json"
    result = subprocess.run([sys.executable, "-m", "changeguard.cli", "run-selected",
        "--repo", str(repo), "--recommendation", str(recommendation), "--python", sys.executable,
        "--output", str(output)], capture_output=True, text=True)
    assert result.returncode == 1
    assert output.exists()
    assert any(item["outcome"] == "failed" for item in json.loads(output.read_text())["selected_run"]["outcomes"].values())
