"""Final-study validity and reporting, including an actual paired pytest run."""

import json
import sys
from pathlib import Path

import pytest
from test_pipeline import command, make_repository

from changeguard.calibrated_training import check_partitions, temporal_partition
from changeguard.evaluation_provenance import validate_held_out
from changeguard.evaluator import compare_runs
from changeguard.final_evaluation import METHODS, independent_summary, run_study, validate_manifest


def test_linked_tasks_and_commits_never_cross_split_boundaries():
    rows = [
        {
            "repository_id": "repo",
            "task_id": str(i),
            "commit_sha": str(i),
            "committed_at": f"2025-01-{i + 1:02d}T00:00:00Z",
        }
        for i in range(10)
    ]
    rows[8]["task_id"] = rows[0]["task_id"]
    training, calibration = temporal_partition(rows)
    assert not {r["task_id"] for r in training} & {r["task_id"] for r in calibration}
    assert not {r["commit_sha"] for r in training} & {r["commit_sha"] for r in calibration}
    assert max(r["committed_at"] for r in training) < min(r["committed_at"] for r in calibration)
    duplicate = [{**rows[0], "label_test_failed": 0}, {**rows[1], "label_test_failed": 1}]
    with pytest.raises(ValueError, match="overlap"):
        check_partitions(duplicate, [{**r, "commit_sha": "other"} for r in duplicate], duplicate)


def test_model_evaluation_requires_older_disjoint_training_and_calibration():
    with pytest.raises(ValueError, match="provenance"):
        validate_held_out({}, "new/repo", "2026-01-01")
    part = {"verified": True, "repositories": ["old/repo"], "max_timestamp": "2025-01-01"}
    bundle = {"evaluation_provenance": {"training": part, "calibration": part}}
    validate_held_out(bundle, "new/repo", "2026-01-01")
    with pytest.raises(ValueError, match="appears"):
        validate_held_out(bundle, "old/repo", "2026-01-01")
    with pytest.raises(ValueError, match="older"):
        validate_held_out(bundle, "new/repo", "2024-01-01")


@pytest.mark.parametrize(
    "selected",
    [
        {"a": {"outcome": "failed"}},
        {"absent": {"outcome": "passed"}},
        {"a": {"outcome": "error"}},
    ],
)
def test_inconsistent_or_infrastructure_comparisons_do_not_publish_quality(selected):
    result = compare_runs(
        {"outcomes": selected, "wall_time_seconds": 1},
        {
            "valid_completed_run": True,
            "outcomes": {"a": {"outcome": "passed"}},
            "wall_time_seconds": 2,
        },
    )
    assert not result["comparison_valid"]
    assert result["regression_recall"] is None and result["time_saved_fraction"] is None
    assert result["invalid_reasons"]


def test_repeated_trials_do_not_inflate_repository_weight_or_create_fault_labels():
    rows = [
        {
            "repository_id": repo,
            "commit_sha": "commit",
            "method": "random",
            "status": "completed",
            "comparison": {
                "comparison_valid": True,
                "time_saved_fraction": value,
                "regression_recall": None,
                "test_reduction": 0.5,
            },
        }
        for repo, value, repetitions in [("one", 0.0, 100), ("two", 1.0, 1)]
        for _ in range(repetitions)
    ]
    metric = independent_summary(rows)["random"]["metrics"]
    assert metric["time_saved_fraction"]["repository_macro_mean"] == 0.5
    assert metric["time_saved_fraction"]["contributing_repositories"] == 2
    assert metric["time_saved_fraction"]["repository_bootstrap_95pct"] is None
    assert metric["regression_recall"]["repository_macro_mean"] is None


def test_manifest_rejects_mutable_duplicate_and_invalid_studies():
    case = {"repo": "example", "repository_id": "org/repo", "commit": "a" * 40}
    validate_manifest({"schema_version": 1, "cases": [case]})
    for change in (
        {"cases": [case, case]},
        {"cases": [{**case, "commit": "HEAD"}]},
        {"cases": [{**case, "budget_seconds": float("nan")}]},
        {"random_seeds": [1, 1]},
    ):
        with pytest.raises(ValueError):
            validate_manifest({"schema_version": 1, "cases": [case], **change})


def test_real_final_study_preserves_missing_methods_and_exports_actual_results(tmp_path):
    repo = make_repository(tmp_path)
    (repo / "tests/conftest.py").write_text("# A collection helper, not a test file.\n", encoding="utf-8")
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "source change"], repo)
    from changeguard.git_analyser import resolve_commit

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "repetitions": 1,
                "random_seeds": [42],
                "cases": [
                    {
                        "repo": str(repo),
                        "repository_id": "fixture/repo",
                        "commit": resolve_commit(repo),
                        "budget_seconds": 30,
                        "python_executable": sys.executable,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "evaluation"
    report = run_study(manifest, output)
    assert {r["method"] for r in report["trials"]} == set(METHODS)
    # Collection helpers are no longer proposed as executable test files.
    assert "tests/conftest.py" not in report["cases"][0]["excluded_static_candidates"]
    assert all(
        report["summary"][m]["valid_trials"] == 1
        for m in ("full_suite", "random", "dependency_only")
    )
    assert all(
        report["summary"][m]["unavailable_trials"] == 1
        for m in ("coverage_only", "history_only", "ml_only", "hybrid")
    )
    assert report["readiness"]["fault_observations"] == 0
    assert (
        report["summary"]["dependency_only"]["metrics"]["regression_recall"][
            "repository_macro_mean"
        ]
        is None
    )
    assert "not established" in report["conclusion"]
    for name in (
        "final-evaluation.json",
        "trial-results.csv",
        "time-saved.svg",
        "failure-recall.svg",
        "FINAL_REPORT.md",
        "final-report.html",
    ):
        assert (output / name).is_file()
    assert "<svg" in (output / "time-saved.svg").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="overwritten"):
        run_study(manifest, output)


def test_adaptive_execution_preserves_random_or_baseline_plan_order(monkeypatch, tmp_path):
    from changeguard import runner

    seen = []

    def execute(args, cwd, timeout, log, env=None):
        seen.append(next(str(arg) for arg in args if str(arg) in {"first.py", "second.py"}))
        xml = next(arg.split("=", 1)[1] for arg in args if str(arg).startswith("--junitxml="))
        Path(xml).write_text(
            '<testsuite><testcase classname="x" name="test_x" time="0.01"/></testsuite>',
            encoding="utf-8",
        )
        return {"exit_code": 0, "timed_out": False, "wall_time_seconds": 0.1, "log_tail": ""}

    monkeypatch.setattr(runner, "execute_process", execute)
    plan = [
        {
            "test_file": "first.py",
            "risk_score": 0.1,
            "estimated_duration": 0.1,
            "is_direct_candidate": False,
        },
        {
            "test_file": "second.py",
            "risk_score": 0.9,
            "estimated_duration": 0.1,
            "is_direct_candidate": True,
        },
    ]
    runner.run_plan(tmp_path, Path(sys.executable), tmp_path, plan, 10, preserve_order=True)
    assert seen == ["first.py", "second.py"]


def test_coverage_uses_source_contexts_and_ignores_report_fail_under(monkeypatch, tmp_path):
    import subprocess

    from changeguard import coverage_collector as collector
    repo = make_repository(tmp_path)
    environment = tmp_path / "env"
    environment.mkdir()
    def execute(args, cwd, timeout, log, env=None):
        assert "--cov=src" in args and "--cov-fail-under=0" in args
        assert "--cov-context=test" not in args
        assert "coverage_data" in env["PYTHONPATH"]
        junit = next(arg.split("=", 1)[1] for arg in args if str(arg).startswith("--junitxml="))
        Path(junit).write_text('<testsuite><testcase classname="tests.test_maths" name="test_add" time=".1"/></testsuite>', encoding="utf-8")
        (environment / "coverage_data/coverage.json").write_text(json.dumps({"files": {"src/maths.py": {"contexts": {"2": ["tests/test_maths.py::file"]}}}}), encoding="utf-8")
        return {"exit_code": 0, "timed_out": False, "log_tail": ""}
    def export(args, **kwargs):
        assert "--fail-under=0" in args
        return subprocess.CompletedProcess(args, 0, "exported", "")
    monkeypatch.setattr(collector, "execute_process", execute)
    monkeypatch.setattr(collector.subprocess, "run", export)
    mapping, _, _ = collector._run_with_coverage(repo, environment, "-m pytest", 2, "file")
    assert mapping == {"tests/test_maths.py": {"src/maths.py": {2}}}


def test_coverage_rejects_interrupted_run_without_junit(monkeypatch, tmp_path):
    from changeguard import coverage_collector as collector
    from changeguard.utils import ChangeGuardError
    repo = make_repository(tmp_path)
    environment = tmp_path / "env"
    environment.mkdir()
    monkeypatch.setattr(collector, "execute_process", lambda *a, **k: {"exit_code": 1, "timed_out": False, "log_tail": "interrupted"})
    with pytest.raises(ChangeGuardError, match="completed JUnit"):
        collector._run_with_coverage(repo, environment, "-m pytest", 2, "file")


def test_preparation_retains_other_cases_and_records_timeout(monkeypatch, tmp_path):
    import subprocess

    import scripts.prepare_final_study as preparation
    case = {"repository_id": "org/one", "repo": "one", "commit": "a"*40, "install_command": "-m pip install .", "test_command": "-m pytest"}
    other = {**case, "repository_id": "org/two", "repo": "two"}
    directory = tmp_path / "evidence"
    directory.mkdir()
    common = {"schema_version": 1, "repetitions": 1, "random_seeds": [42]}
    (directory / "manifest.json").write_text(json.dumps({**common, "cases": [case, other]}), encoding="utf-8")
    source = tmp_path / "source.json"
    source.write_text(json.dumps({**common, "cases": [case]}), encoding="utf-8")
    monkeypatch.setattr(preparation, "open_repository", lambda value: type("Repo", (), {"path": tmp_path})())
    monkeypatch.setattr(preparation, "first_parent", lambda *args: "b"*40)
    def outcomes(repo, limit, output, *args):
        output.write_text("{}", encoding="utf-8")
        return {"collection_failures": []}
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("coverage", 2)
    monkeypatch.setattr(preparation, "collect_outcomes", outcomes)
    monkeypatch.setattr(preparation, "collect_coverage", timeout)
    result = preparation.prepare(source, directory, resume=True)
    data = json.loads(result.read_text())
    assert len(data["cases"]) == 2
    status = json.loads(next(directory.glob("*/collection-status.json")).read_text())
    assert status["errors"][0]["stage"] == "coverage"
    assert next(directory.glob("*/outcomes.json")).is_file()


def test_pure_ml_research_baseline_preserves_ood_evidence_without_changing_production(tmp_path):
    from dataclasses import replace

    import joblib
    import numpy as np
    from sklearn.dummy import DummyClassifier

    from changeguard.final_evaluation import pure_ml_pool
    from changeguard.model import FEATURE_COLUMNS
    from changeguard.selector import build_candidates
    repo = make_repository(tmp_path)
    pool = [replace(c, is_ood=True) for c in build_candidates(repo, "HEAD", {}, [], use_ml=False)]
    model = DummyClassifier(strategy="constant", constant=1).fit(np.zeros((2, len(FEATURE_COLUMNS))), [0, 1])
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": model, "features": FEATURE_COLUMNS}, path)
    baseline = pure_ml_pool(repo, "HEAD", path, pool, None, None)
    assert baseline[0].risk_score == 1 and baseline[0].is_ood
    assert baseline[0].scoring_mode == "research_ml_only_without_abstention"
    assert not baseline[0].is_direct_candidate
    assert pool[0].is_direct_candidate and pool[0].failure_probability is None


def test_training_dates_are_compared_as_utc_not_raw_strings(tmp_path, monkeypatch):
    import csv

    from changeguard import model as models
    from changeguard.calibrated_training import train
    from changeguard.model import FEATURE_COLUMNS
    monkeypatch.setattr(models, "_pipelines", lambda: {})
    fields = ["split", "repository_id", "task_id", "commit_sha", "committed_at", "label_available", "label_test_failed", *FEATURE_COLUMNS]
    dataset = tmp_path / "dates.csv"
    dates = ["2025-01-01T08:00:00+05:00", "2025-01-01T09:00:00+05:00", "2025-01-01T05:00:00Z", "2025-01-01T06:00:00Z", "2025-01-01T07:00:00Z", "2025-01-01T08:00:00Z"]
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, date in enumerate(dates):
            writer.writerow({**dict.fromkeys(FEATURE_COLUMNS, 0), "split": ["train", "validation", "test"][i//2], "repository_id": "fixture", "task_id": str(i), "commit_sha": str(i), "committed_at": date, "label_available": 1, "label_test_failed": i%2})
    result = train(dataset, tmp_path / "models", tmp_path / "reports")
    assert result["row_counts"] == {"train": 2, "validation": 2, "test": 2}


def test_repeated_history_is_cached_by_immutable_commit_and_cannot_be_poisoned(tmp_path, monkeypatch):
    from changeguard import git_analyser as git
    repo = make_repository(tmp_path)
    calls = []
    original = git.run_command
    def run(args, **kwargs):
        calls.append(args)
        return original(args, **kwargs)
    monkeypatch.setattr(git, "run_command", run)
    first = git.history(repo, 10)
    original_sha = first[0]["sha"]
    first[0]["message"] = "poison"
    first[0]["changed_files"].append("phantom.py")
    count = len(calls)
    second = git.history(repo, 10)
    assert len(calls)-count == 1  # Resolves HEAD, but does not repeat all diffs.
    assert second[0]["message"] != "poison" and "phantom.py" not in second[0]["changed_files"]
    command(["git", "commit", "--allow-empty", "-m", "new tip"], repo)
    assert git.history(repo, 10)[0]["sha"] != original_sha


def test_rounded_zero_historical_duration_is_explicit_unknown_cost_not_a_crash(tmp_path):
    from changeguard.git_analyser import resolve_commit
    from changeguard.selector import build_candidates
    repo = make_repository(tmp_path)
    parent = resolve_commit(repo)
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "implementation change"], repo)
    candidates = build_candidates(repo, "HEAD", {}, [], history_outcomes={parent: {"tests.test_maths::test_add": {"outcome": "passed", "duration_seconds": 0.0}}}, use_ml=False)
    assert candidates[0].estimated_duration == 10
    assert candidates[0].duration_source == "rounded_zero_default"
    assert any("rounded to zero" in message for message in candidates[0].warnings)


def test_reference_inventory_filter_uses_no_failure_labels(tmp_path):
    from dataclasses import replace

    from changeguard.final_evaluation import reference_inventory_pool
    from changeguard.selector import build_candidates
    repo = make_repository(tmp_path)
    pool = build_candidates(repo, "HEAD", {}, [], use_ml=False)
    pool += [replace(pool[0], test_file="tests/conftest.py"), replace(pool[0], test_file="tests/property/test_optin.py")]
    reference = {"outcomes": {"tests.test_maths::test_add": {"outcome": "failed"}}}
    assert [c.test_file for c in reference_inventory_pool(pool, reference)] == ["tests/test_maths.py"]
    reference["outcomes"]["tests.test_maths::test_add"]["outcome"] = "passed"
    assert [c.test_file for c in reference_inventory_pool(pool, reference)] == ["tests/test_maths.py"]
