from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from changeguard.benchmark_builder import (
    _changed_source_files,
    _git_history_signals,
    _resolve_test_node,
)
from changeguard.benchmark_ingester import benchmark_outcomes
from changeguard.change_analyser import build_change_report
from changeguard.cli import analyse
from changeguard.dependency_analyser import build_dependency_graph, infer_test_relationships
from changeguard.feature_builder import (
    _outcomes_by_test_file,
    build_historical_dataset,
    compute_coverage_for_changed_code,
)
from changeguard.git_analyser import resolve_commit
from changeguard.model import (
    FEATURE_COLUMNS,
    train_and_compare,
    train_cross_project,
    train_with_calibration,
)
from changeguard.outcome_collector import exclude_persistent_failures, parse_junit_xml
from changeguard.selector import (
    TestCandidate,
    build_dependency_candidates,
    greedy_knapsack_selection,
)
from changeguard.test_discovery import discover
from changeguard.uncertainty import UncertaintyResult, select_with_fallback


def command(args: list[str], cwd: Path) -> None:
    subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)


def make_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "sample"
    (repository / "src").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repository / "tests" / "test_maths.py").write_text("from src.maths import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    command(["git", "init"], repository)
    command(["git", "config", "user.email", "test@example.com"], repository)
    command(["git", "config", "user.name", "Test User"], repository)
    command(["git", "add", "."], repository)
    command(["git", "commit", "-m", "initial commit"], repository)
    return repository


def test_discovery_and_dependency_graph(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    sources, tests = discover(repository)
    assert "src/maths.py" in sources
    assert tests == ["tests/test_maths.py"]
    assert build_dependency_graph(repository)["tests/test_maths.py"] == ["src/maths.py"]


def test_analysis_does_not_run_target_tests(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    report = analyse(str(repository), "HEAD", 5)
    assert report["commit"]["message"] == "initial commit"
    assert report["discovery"]["test_file_count"] == 1
    assert report["direct_test_relationships"]["tests/test_maths.py"] == ["src/maths.py"]
    assert report["source_to_test_relationships"]["tests/test_maths.py"][0]["reason"] == "imports the source module"


def test_filename_heuristic_is_marked_as_such() -> None:
    relationships = infer_test_relationships(["src/parser.py"], ["tests/test_parser.py"], {"tests/test_parser.py": []})
    assert relationships["tests/test_parser.py"] == [
        {"source_file": "src/parser.py", "reason": "test filename matches source filename"}
    ]


def test_cli_writes_a_json_report(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    output = tmp_path / "analysis.json"
    completed = subprocess.run(
        [sys.executable, "-m", "changeguard.cli", "analyse", "--repo", str(repository), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Saved ChangeGuard report" in completed.stdout
    assert output.exists()


def test_change_report_identifies_changed_function_and_direct_test(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "src/maths.py"], repository)
    command(["git", "commit", "-m", "change addition"], repository)
    sources, tests = discover(repository)
    report = build_change_report(repository, "HEAD", sources, tests, build_dependency_graph(repository))
    assert report["changed_python_files"] == ["src/maths.py"]
    assert report["changed_symbols"]["src/maths.py"]["functions_and_classes"] == [{"symbol": "add", "change": "modified"}]
    assert report["directly_affected_tests"] == ["tests/test_maths.py"]
    assert report["dependency_depth"]["tests/test_maths.py"] == 1


def test_historical_dataset_uses_only_older_outcomes(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    first_sha = resolve_commit(repository)
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "src/maths.py"], repository)
    command(["git", "commit", "-m", "change addition"], repository)
    second_sha = resolve_commit(repository)
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps({
        first_sha: {"tests/test_maths.py": {"outcome": "passed", "duration_seconds": 0.1}},
        second_sha: {"tests/test_maths.py": {"outcome": "failed", "duration_seconds": 0.2}},
    }), encoding="utf-8")
    rows, summary = build_historical_dataset(repository, 2, outcomes)
    first_row, second_row = rows
    assert first_row["has_historical_test_data"] == 0
    assert second_row["has_historical_test_data"] == 1
    assert second_row["recent_failure_rate"] == 0.0
    assert second_row["label_test_failed"] == 1
    assert summary["fallback_mode"] is False


def test_trains_all_three_classifiers(tmp_path: Path) -> None:
    dataset = tmp_path / "labelled.csv"
    fields = ["split", "label_available", "label_test_failed", *FEATURE_COLUMNS]
    rows = []
    for index, split in enumerate(["train"] * 6 + ["validation"] * 2 + ["test"] * 2):
        failed = index % 2
        row = dict.fromkeys(fields, "0")
        row.update({"split": split, "label_available": "1", "label_test_failed": str(failed)})
        for feature_index, feature in enumerate(FEATURE_COLUMNS):
            row[feature] = str((index + feature_index) % 4 if feature != "recent_failure_rate" else failed * 0.5)
        rows.append(row)
    import csv
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = train_and_compare(dataset, tmp_path / "models", tmp_path / "reports")
    assert set(result["models"]) == {"logistic_regression", "random_forest", "gradient_boosting", "changeguard_hybrid"}
    assert (tmp_path / "models" / "gradient_boosting.joblib").exists()


def test_calibrated_training_uses_a_held_out_validation_split(tmp_path: Path) -> None:
    dataset = tmp_path / "labelled.csv"
    fields = ["split", "label_available", "label_test_failed", *FEATURE_COLUMNS]
    rows = []
    for index, split in enumerate(["train"] * 8 + ["validation"] * 4 + ["test"] * 4):
        failed = index % 2
        row = dict.fromkeys(fields, "0")
        row.update({"split": split, "label_available": "1", "label_test_failed": str(failed)})
        for feature_index, feature in enumerate(FEATURE_COLUMNS):
            row[feature] = str((index + feature_index) % 4)
        rows.append(row)
    import csv
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = train_with_calibration(dataset, tmp_path / "models", tmp_path / "reports", "platt")
    assert set(result["models"]) == {"logistic_regression", "random_forest", "gradient_boosting"}
    assert (tmp_path / "models" / "logistic_regression_calibrated.joblib").exists()


def test_cross_project_training_holds_out_a_repository(tmp_path: Path) -> None:
    dataset = tmp_path / "cross-project.csv"
    fields = ["repository_id", "label_available", "label_test_failed", *FEATURE_COLUMNS]
    rows = []
    for repo in ("one/repo", "two/repo"):
        for index in range(6):
            failed = index % 2
            row = dict.fromkeys(fields, "0")
            row.update({"repository_id": repo, "label_available": "1", "label_test_failed": str(failed)})
            for feature_index, feature in enumerate(FEATURE_COLUMNS):
                row[feature] = str((index + feature_index) % 3)
            rows.append(row)
    import csv
    with dataset.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = train_cross_project(dataset, tmp_path / "reports")
    assert result["evaluated_fold_count"] == 2


def test_junit_parser_records_test_failure_and_duration(tmp_path: Path) -> None:
    report = tmp_path / "junit.xml"
    report.write_text("<testsuites><testsuite><testcase classname='tests.test_math' name='test_add' time='0.125'/><testcase classname='tests.test_math' name='test_subtract' time='0.25'><failure/></testcase></testsuite></testsuites>", encoding="utf-8")
    outcomes = parse_junit_xml(report)
    assert outcomes["tests.test_math::test_add"] == {"outcome": "passed", "duration_seconds": 0.125}
    assert outcomes["tests.test_math::test_subtract"]["outcome"] == "failed"


def test_outcomes_aggregate_junit_nodes_to_test_file() -> None:
    raw = {"sha": {"tests.test_math::test_add": {"outcome": "passed", "duration_seconds": 0.1}, "tests.test_math::test_subtract": {"outcome": "failed", "duration_seconds": 0.2}}}
    assert _outcomes_by_test_file(raw, ["tests/test_math.py"]) == {"sha": {"tests/test_math.py": {"outcome": "failed", "duration_seconds": 0.30000000000000004}}}


def test_persistent_failure_is_excluded_from_outcomes() -> None:
    results = {str(index): {"tests.test_x::test_env": {"outcome": "failed"}, "tests.test_y::test_ok": {"outcome": "passed"}} for index in range(3)}
    assert exclude_persistent_failures(results) == ["tests.test_x::test_env"]
    assert all("tests.test_x::test_env" not in values for values in results.values())


def test_swe_bench_labels_import_to_test_file_outcomes(tmp_path: Path) -> None:
    records = tmp_path / "benchmark.jsonl"
    records.write_text(json.dumps({"repo": "pallets/flask", "base_commit": "abc", "FAIL_TO_PASS": '["tests.test_app::test_bug"]', "PASS_TO_PASS": '["tests.test_cli::test_help"]'}) + "\n", encoding="utf-8")
    output = tmp_path / "outcomes.json"
    result = benchmark_outcomes(records, output, "pallets/flask")
    imported = json.loads(output.read_text(encoding="utf-8"))
    assert result["records_imported"] == 1
    assert imported["abc"]["tests/test_app.py"]["outcome"] == "failed"
    assert imported["abc"]["tests/test_cli.py"]["outcome"] == "passed"


def test_swe_bench_patch_extracts_only_changed_source_files() -> None:
    patch = "diff --git a/src/app.py b/src/app.py\n--- a/src/app.py\n+++ b/src/app.py\ndiff --git a/tests/test_app.py b/tests/test_app.py\n"
    assert _changed_source_files(patch, ["src/app.py"]) == ["src/app.py"]


def test_swe_bench_unittest_identifier_resolves_to_test_file() -> None:
    assert _resolve_test_node("test_thing (test_utils.tests.ExampleTests)", ["tests/test_utils/tests.py"]) == "tests/test_utils/tests.py"


def test_git_history_features_only_use_commits_before_base_revision(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "src/maths.py"], repository)
    command(["git", "commit", "-m", "source change"], repository)
    changed_count, cochanges = _git_history_signals(repository, "HEAD", ["src/maths.py"], ["tests/test_maths.py"])
    assert changed_count == 1
    assert cochanges == {"tests/test_maths.py": 1}


def test_collect_outcomes_cli_preserves_requested_json(monkeypatch, tmp_path: Path, capsys) -> None:
    from changeguard import cli
    output = tmp_path / "outcomes.json"
    monkeypatch.setattr(cli, "open_repository", lambda value: type("Repo", (), {"path": tmp_path})())
    def fake_collect(*args):
        output.write_text('{"abc": {}}', encoding="utf-8")
        summary = output.with_suffix(".summary.json")
        summary.write_text("{}", encoding="utf-8")
        return {"outcomes_path": str(output), "summary_path": str(summary)}
    monkeypatch.setattr(cli, "collect_outcomes", fake_collect)
    assert cli.main(["collect-outcomes", "--repo", "ignored", "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == '{"abc": {}}'


# Budgeted selection tests

def test_coverage_fraction_computation() -> None:
    coverage_mapping = {
        "coverage_mappings": {
            "tests/test_a.py": {"src/a.py": [1, 2, 3], "src/b.py": [10, 20]},
            "tests/test_b.py": {"src/a.py": [1, 2]},
        }
    }
    changed_files = [
        {"path": "src/a.py"},
        {"path": "src/b.py"},
        {"path": "src/c.py"},  # not covered by any test
    ]
    fractions = compute_coverage_for_changed_code(coverage_mapping, changed_files)
    # test_a covers 2 of 3 changed source files
    assert fractions["tests/test_a.py"] == 2/3
    # test_b covers 1 of 3 changed source files
    assert fractions["tests/test_b.py"] == 1/3


def test_greedy_knapsack_selection_basic() -> None:
    candidates = [
        TestCandidate("tests/test_a.py", 0.9, 10.0, 1, True, False, 0.5, None, 0, []),
        TestCandidate("tests/test_b.py", 0.5, 5.0, 2, False, True, 0.0, None, 0, []),
        TestCandidate("tests/test_c.py", 0.1, 20.0, -1, False, False, 0.0, None, 0, []),
    ]
    result = greedy_knapsack_selection(candidates, 15.0)
    assert result.total_estimated_time <= 15.0
    # Should select test_a (10s) and test_b (5s) = 15s
    selected_files = {c.test_file for c in result.selected_tests}
    assert "tests/test_a.py" in selected_files
    assert "tests/test_b.py" in selected_files
    assert "tests/test_c.py" not in selected_files


def test_greedy_knapsack_prefers_high_value_low_cost() -> None:
    # High risk, low duration should be preferred
    candidates = [
        TestCandidate("tests/test_fast_high_risk.py", 0.9, 1.0, 1, True, False, 0.0, None, 0, []),
        TestCandidate("tests/test_slow_low_risk.py", 0.2, 50.0, -1, False, False, 0.0, None, 0, []),
    ]
    result = greedy_knapsack_selection(candidates, 10.0)
    selected_files = {c.test_file for c in result.selected_tests}
    assert "tests/test_fast_high_risk.py" in selected_files


def test_greedy_knapsack_never_exceeds_the_budget() -> None:
    candidates = [
        TestCandidate("tests/test_expensive.py", 1.0, 11.0, 1, True, False, 0.0, None, 0, []),
        TestCandidate("tests/test_small.py", 0.5, 4.0, 1, True, False, 0.0, None, 0, []),
    ]
    result = greedy_knapsack_selection(candidates, budget_seconds=10.0)
    assert result.total_estimated_time <= 10.0
    assert [candidate.test_file for candidate in result.selected_tests] == ["tests/test_small.py"]


def test_uncertainty_fallback_replaces_candidate_score() -> None:
    candidate = TestCandidate("tests/test_math.py", 0.1, 1.0, 1, True, False, 0.0, None, 0, [])
    uncertainty = UncertaintyResult(0.1, 0.6, 0.3, 0.9, True, 0.1, True)
    selected, reasons = select_with_fallback([candidate], [uncertainty], 10.0)
    assert selected[0].risk_score == 0.9
    assert "FALLBACK" in reasons[0]


def test_build_dependency_candidates_creates_candidates(tmp_path: Path) -> None:
    # Create a simple repo
    repository = tmp_path / "sample"
    (repository / "src").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repository / "tests" / "test_maths.py").write_text("from src.maths import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    import subprocess
    def command(args: list[str], cwd: Path) -> None:
        subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)
    command(["git", "init"], repository)
    command(["git", "config", "user.email", "test@example.com"], repository)
    command(["git", "config", "user.name", "Test User"], repository)
    command(["git", "add", "."], repository)
    command(["git", "commit", "-m", "initial commit"], repository)

    candidates = build_dependency_candidates(repository, "HEAD", [], None, None)
    assert len(candidates) == 1
    assert candidates[0].test_file == "tests/test_maths.py"
    assert candidates[0].is_direct_candidate is True
    assert candidates[0].dependency_distance == 1


def test_recommend_cli_uses_safe_dependency_fallback(tmp_path: Path) -> None:
    repository = make_repository(tmp_path)
    completed = subprocess.run(
        [
            sys.executable, "-m", "changeguard.cli", "recommend",
            "--repo", str(repository), "--commit", "HEAD", "--budget-seconds", "10",
            "--model-dir", str(tmp_path / "no-models"),
        ],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(completed.stdout)
    assert report["total_estimated_time"] <= 10.0
    assert report["selected_tests"][0]["test_file"] == "tests/test_maths.py"
    assert report["selected_tests"][0]["is_direct_candidate"] is True


def test_historical_dataset_rejects_unidentified_stale_coverage(tmp_path: Path) -> None:
    repository = tmp_path / "sample"
    (repository / "src").mkdir(parents=True)
    (repository / "tests").mkdir()
    (repository / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repository / "src" / "maths.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repository / "tests" / "test_maths.py").write_text("from src.maths import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    import subprocess
    def command(args: list[str], cwd: Path) -> None:
        subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)
    command(["git", "init"], repository)
    command(["git", "config", "user.email", "test@example.com"], repository)
    command(["git", "config", "user.name", "Test User"], repository)
    command(["git", "add", "."], repository)
    command(["git", "commit", "-m", "initial commit"], repository)

    # Create a fake coverage mapping
    coverage_path = tmp_path / "coverage.json"
    coverage_path.write_text(json.dumps({
        "coverage_mappings": {
            "tests/test_maths.py": {"src/maths.py": [1, 2, 3]},
        },
        "commit_sha": "abc",
    }), encoding="utf-8")

    rows, summary = build_historical_dataset(repository, 1, coverage_path=coverage_path)
    assert len(rows) == 1
    # The coverage_for_changed_code should be populated (not None)
    # Since we have 1 changed source file (src/maths.py in initial commit)
    # and the test covers it
    # Note: initial commit has no parent so changed_files might be all files
    # The important thing is the feature is not None
    assert rows[0]["coverage_for_changed_code"] is None
    assert summary["coverage_populated_row_count"] == 0
    assert summary["schema_version"] == "dataset-v1"


def test_config_load_reads_utf8_and_rejects_unknown_keys(tmp_path: Path) -> None:
    from changeguard.config_manager import ChangeGuardConfig

    config_path = tmp_path / "config.yml"
    config_path.write_text("budget:\n  default_budget_seconds: 90\n", encoding="utf-8")
    assert ChangeGuardConfig.load(config_path).budget.default_budget_seconds == 90

    bad_path = tmp_path / "bad.yml"
    bad_path.write_text("budget:\n  not_a_real_key: 1\n", encoding="utf-8")
    try:
        ChangeGuardConfig.load(bad_path)
    except ValueError as exc:
        assert "not_a_real_key" in str(exc)
    else:
        raise AssertionError("unknown config key should raise ValueError")


def test_config_load_rejects_non_mapping_document(tmp_path: Path) -> None:
    from changeguard.config_manager import ChangeGuardConfig

    path = tmp_path / "list.yml"
    path.write_text("- just\n- a list\n", encoding="utf-8")
    try:
        ChangeGuardConfig.load(path)
    except ValueError as exc:
        assert "mapping" in str(exc)
    else:
        raise AssertionError("non-mapping YAML should raise ValueError")


def test_recommend_cli_uses_ml_model_on_the_fly(tmp_path: Path) -> None:
    import joblib
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline

    repository = make_repository(tmp_path)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    pipeline = Pipeline([("model", DummyClassifier(strategy="constant", constant=1))])
    pipeline.fit([[0.0] * len(FEATURE_COLUMNS), [1.0] * len(FEATURE_COLUMNS)], [0, 1])
    joblib.dump({"pipeline": pipeline, "features": FEATURE_COLUMNS}, model_dir / "global-gradient_boosting.joblib")

    completed = subprocess.run(
        [
            sys.executable, "-m", "changeguard.cli", "recommend",
            "--repo", str(repository), "--commit", "HEAD", "--budget-seconds", "10",
            "--model-dir", str(model_dir),
            "--allow-cold-start",
        ],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(completed.stdout)
    assert report["scoring_mode"] == "ml_model:global-gradient_boosting"
    assert report["selected_tests"][0]["test_file"] == "tests/test_maths.py"
    assert any(part.startswith("Model risk score:") for part in report["selected_tests"][0]["explanation"])





def test_api_error_helper_preserves_stdout():
    from app.api import error_detail
    assert error_detail("ChangeGuard error: bad repo", "") == "ChangeGuard error: bad repo"


