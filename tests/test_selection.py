import json
from dataclasses import replace

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from test_pipeline import command, make_repository

from changeguard.feature_builder import _outcomes_by_test_file
from changeguard.git_analyser import resolve_commit
from changeguard.model import FEATURE_COLUMNS
from changeguard.selector import (
    STRATEGIES,
    TestCandidate,
    build_candidates,
    compute_coverage_for_changed_code,
    greedy_knapsack_selection,
)
from changeguard.utils import run_command


def candidate(name="tests/a.py", risk=.8, duration=1., direct=True):
    return TestCandidate(name, risk, duration, 1 if direct else -1, direct, False, .5, .2, 1, [])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
def test_invalid_budgets_are_rejected(bad):
    with pytest.raises(ValueError):
        greedy_knapsack_selection([candidate()], bad)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_invalid_durations_are_rejected(bad):
    with pytest.raises(ValueError):
        greedy_knapsack_selection([candidate(duration=bad)], 10)


def test_direct_priority_zero_filter_and_exact_runtime():
    direct = replace(candidate(duration=1.006), coverage_fraction=0.)
    cheap = replace(candidate("tests/cheap.py", .1, .001, False), coverage_fraction=0.)
    result = greedy_knapsack_selection([cheap, direct], 1.006)
    assert result.selected_tests == [direct]
    assert result.total_estimated_time == 1.006
    assert result.total_estimated_time <= result.budget_seconds
    zero = replace(candidate(risk=0., direct=False), coverage_fraction=0., historical_failure_rate=None)
    assert greedy_knapsack_selection([zero], 10).selected_tests == []
    assert result.regression_recall_estimate is None
    assert result.precision_estimate is None


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_respect_budget_and_are_reproducible(strategy):
    candidates = [candidate(f"tests/test_{i}.py", .1 + i*.1, i+1.) for i in range(6)]
    first = greedy_knapsack_selection(candidates, 7., strategy=strategy, top_k=2)
    second = greedy_knapsack_selection(candidates, 7., strategy=strategy, top_k=2)
    assert first == second
    assert sum(c.estimated_duration for c in first.selected_tests) <= 7.
    if strategy == "top_k":
        assert len(first.selected_tests) <= 2


def test_duplicate_candidates_are_not_charged_twice():
    c = candidate()
    assert greedy_knapsack_selection([c, c], 10).total_estimated_time == 1.
    with pytest.raises(ValueError, match="Conflicting"):
        greedy_knapsack_selection([c, replace(c, estimated_duration=3.)], 10)


def model(tmp_path, features=FEATURE_COLUMNS):
    pipeline = Pipeline([("model", DummyClassifier(strategy="constant", constant=1))])
    pipeline.fit(np.zeros((2, len(FEATURE_COLUMNS))), [0, 1])
    path = tmp_path / "global-gradient_boosting.joblib"
    joblib.dump({"pipeline": pipeline, "features": features}, path)
    return {path.stem: path}


def test_model_low_history_schema_and_corruption_fallback(tmp_path):
    repo = make_repository(tmp_path)
    artifacts = model(tmp_path)
    safe = build_candidates(repo, "HEAD", artifacts, [])
    assert safe[0].scoring_mode == "dependency_fallback"
    explicit = build_candidates(repo, "HEAD", artifacts, [], allow_cold_start=True)
    assert explicit[0].scoring_mode.startswith("ml_model:")
    artifacts = model(tmp_path, list(reversed(FEATURE_COLUMNS)))
    invalid = build_candidates(repo, "HEAD", artifacts, [], allow_cold_start=True)
    assert invalid[0].scoring_mode == "dependency_fallback"
    assert any("schema" in warning for warning in invalid[0].warnings)
    artifacts["global-gradient_boosting"].write_bytes(b"broken artifact")
    invalid = build_candidates(repo, "HEAD", artifacts, [], allow_cold_start=True)
    assert invalid[0].scoring_mode == "dependency_fallback"


def test_csv_cannot_create_phantom_or_duplicate_tests(tmp_path):
    repo = make_repository(tmp_path)
    sha = resolve_commit(repo)
    rows = [{"commit_sha": sha, "test_file": "tests/missing.py"}]*2
    rows += [{"commit_sha": sha, "test_file": "tests/test_maths.py", "test_id": "function", "expected_test_duration_seconds": .001}]*2
    candidates = build_candidates(repo, "HEAD", {}, rows)
    assert [c.test_file for c in candidates] == ["tests/test_maths.py"]
    assert candidates[0].estimated_duration == 10.


def test_parent_coverage_supplies_real_cost_and_changed_line_overlap(tmp_path):
    repo = make_repository(tmp_path)
    parent = resolve_commit(repo)
    common = run_command(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo).strip()
    (repo / "src/maths.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "change"], repo)
    mapping = {"commit_sha": parent, "repository_git_dir": common,
               "coverage_mappings": {"tests/test_maths.py": {"src/maths.py": [2]}},
               "durations": {"tests/test_maths.py": 42.}}
    candidates = build_candidates(repo, "HEAD", {}, [], mapping)
    assert candidates[0].estimated_duration == 43.
    assert candidates[0].estimated_process_overhead_seconds == 1.
    assert candidates[0].duration_source == "parent_coverage"
    assert candidates[0].coverage_fraction == 1.
    assert not greedy_knapsack_selection(candidates, 10).selected_tests
    mapping["commit_sha"] = resolve_commit(repo)
    stale = build_candidates(repo, "HEAD", {}, [], mapping)
    assert stale[0].coverage_fraction == 0.
    assert stale[0].duration_source == "unknown_default"
    assert any("Coverage ignored" in warning for warning in stale[0].warnings)
    assert compute_coverage_for_changed_code({"coverage_mappings": {"t": {"src/maths.py": []}}}, [{"path": "src/maths.py"}]) == {"t": 0.}


def test_junit_class_durations_aggregate_to_the_actual_file():
    result = _outcomes_by_test_file({"sha": {
        "tests.test_x.First::test_a": {"duration_seconds": 2., "outcome": "passed"},
        "tests.test_x.Second::test_b": {"duration_seconds": 3., "outcome": "passed"},
    }}, ["tests/test_x.py"])
    assert result["sha"]["tests/test_x.py"]["duration_seconds"] == 5.


def test_api_forwards_strategy_options_and_rejects_invalid_budget(monkeypatch):
    from fastapi.testclient import TestClient

    from app import api
    captured = []
    def run(args):
        captured.extend(args)
        return 0, json.dumps({"selected_tests": [], "regression_recall_estimate": None}), ""
    monkeypatch.setattr(api, "run_cli_command", run)
    client = TestClient(api.app)
    response = client.post("/recommend", json={"repo": "example", "budget_seconds": 12,
        "strategy": "random", "seed": 7, "top_k": 2, "allow_cold_start": True,
        "unknown_duration_seconds": 30, "model_name": "global-random_forest"})
    assert response.status_code == 200
    assert captured[captured.index("--strategy") + 1] == "random"
    assert captured[captured.index("--seed") + 1] == "7"
    assert "--allow-cold-start" in captured
    assert client.post("/recommend", json={"repo": "example", "budget_seconds": -1}).status_code == 422



