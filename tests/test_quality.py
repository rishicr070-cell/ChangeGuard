
from contextlib import suppress

import numpy as np
from test_pipeline import command, make_repository

from changeguard.coverage_collector import context_coverage
from changeguard.dependency_analyser import build_dependency_graph
from changeguard.feature_builder import build_commit_feature_rows
from changeguard.git_snapshot import python_snapshot
from changeguard.line_coverage import changed_line_coverage
from changeguard.quality_experiment import grouped_split, ranking_metrics, task_balanced_weights
from changeguard.test_discovery import discover


def test_grouped_validation_does_not_split_tasks():
    rows = [{"repository_id": "repo", "task_id": str(task), "commit_sha": str(task),
                 "committed_at": f"2025-01-{task+1:02d}T00:00:00Z", "label_test_failed": index % 2}
            for task in range(10) for index in range(5)]
    training, validation = grouped_split(rows)
    assert {r["task_id"] for r in training}.isdisjoint({r["task_id"] for r in validation})


def test_git_snapshot_matches_clean_checkout_and_ignores_dirty_files(tmp_path):
    repository = make_repository(tmp_path)
    sources, tests, graph = python_snapshot(repository, "HEAD")
    assert (sources, tests) == discover(repository)
    assert graph == build_dependency_graph(repository)
    (repository / "src/maths.py").write_text("import unrelated\n", encoding="utf-8")
    assert python_snapshot(repository, "HEAD")[2] == graph


def test_benchmark_resolves_unittest_method_identifiers():
    from changeguard.benchmark_builder import _resolve_test_node
    assert _resolve_test_node("test_auto (migrations.test_autodetector.Example.test_auto)",
                              ["tests/migrations/test_autodetector.py"]) == "tests/migrations/test_autodetector.py"


def test_bare_test_names_require_unambiguous_source_definition():
    from changeguard.benchmark_builder import _resolve_test_node
    assert _resolve_test_node("test_x", ["tests/a.py"], {"test_x": {"tests/a.py"}}) == "tests/a.py"
    assert _resolve_test_node("test_x", [], {"test_x": {"tests/a.py", "tests/b.py"}}) is None


def test_context_coverage_does_not_assign_other_tests_or_shared_setup_lines(tmp_path):
    data = {"src\\maths.py": {"contexts": {
        "1": [""], "2": ["tests/test_a.py::test_x|run"],
        "3": ["tests/test_b.py::test_y|run"]}}}
    result = context_coverage(data, tmp_path)
    assert result["tests/test_a.py"] == {"src/maths.py": {2}}
    assert result["tests/test_b.py"] == {"src/maths.py": {3}}


def test_file_contexts_flush_at_file_boundaries_not_every_parameter(monkeypatch):
    from types import SimpleNamespace

    from changeguard import file_coverage_plugin as plugin
    calls = []
    collector = SimpleNamespace(switch_context=calls.append)
    monkeypatch.setattr(plugin.coverage.Coverage, "current", lambda: collector)
    items = [SimpleNamespace(nodeid=f"tests/test_a.py::test_case[{i}]") for i in range(100)]
    items.append(SimpleNamespace(nodeid="tests/test_b.py::test_other"))
    for index, item in enumerate(items):
        protocol = plugin.pytest_runtest_protocol(item, items[index+1] if index+1 < len(items) else None)
        next(protocol)
        with suppress(StopIteration):
            next(protocol)
    assert calls == ["tests/test_a.py::file", "", "tests/test_b.py::file", ""]


def test_weights_balance_tasks_and_classes():
    rows = [{"repository_id": "repo", "task_id": "big", "commit_sha": "1", "label_test_failed": 0}] * 100
    rows += [{"repository_id": "repo", "task_id": "big", "commit_sha": "1", "label_test_failed": 1}]
    rows += [{"repository_id": "repo", "task_id": "small", "commit_sha": "2", "label_test_failed": 1}]
    weights = task_balanced_weights(rows)
    assert np.isclose(weights[:100].sum(), weights[100])
    assert np.isclose(weights[:101].sum(), weights[101])


def test_ranking_recall_is_measured_within_each_task():
    rows = [{"repository_id": "repo", "task_id": "one", "commit_sha": "1", "label_test_failed": label}
            for label in (1, 0, 0, 0)]
    result = ranking_metrics(rows, np.array([.9, .3, .2, .1]))
    assert result["mean_task_recall_at_25pct_tests"] == 1.0


def test_changed_line_coverage_uses_parent_line_numbers(tmp_path):
    repository = make_repository(tmp_path)
    from changeguard.git_analyser import resolve_commit
    parent = resolve_commit(repository)
    (repository / "src/maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "."], repository)
    command(["git", "commit", "-m", "regression"], repository)
    result = changed_line_coverage(repository, "HEAD", {
        "commit_sha": parent, "coverage_mappings": {"test_hit": {"src/maths.py": [2]},
                                                       "test_miss": {"src/maths.py": [1]}}})
    assert result["fractions"] == {"test_hit": 1.0, "test_miss": 0.0}
    assert result["is_prior_evidence"]


def test_commit_features_ignore_future_test_outcomes(tmp_path):
    repository = make_repository(tmp_path)
    from changeguard.git_analyser import resolve_commit
    old_sha = resolve_commit(repository)
    (repository / "src/maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "."], repository)
    command(["git", "commit", "-m", "future change"], repository)
    future_sha = resolve_commit(repository)
    rows = build_commit_feature_rows(repository, old_sha, history_outcomes={future_sha: {
        "tests/test_maths.py": {"outcome": "failed", "duration_seconds": 100}}})
    assert rows[0]["has_historical_test_data"] == 0
    assert rows[0]["recent_failure_rate"] is None
