"""Non-executed/erroring tests must never turn into passing training labels."""

import json
import subprocess
from pathlib import Path

import pytest
from test_pipeline import make_repository

from changeguard import outcome_collector as collector
from changeguard.feature_builder import _outcomes_by_test_file


def test_junit_retains_skips_and_setup_errors_without_passing_labels(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text("<testsuite><testcase classname='tests.test_x' name='skipped'><skipped/></testcase><testcase classname='tests.test_x' name='error'><error/></testcase></testsuite>", encoding="utf-8")
    records = collector.parse_junit_xml(path)
    assert {r["outcome"] for r in records.values()} == {"skipped", "error"}
    assert _outcomes_by_test_file({"sha": records}, ["tests/test_x.py"]) == {"sha": {}}


def test_a_setup_error_invalidates_other_passes_from_the_same_file():
    records = {
        "tests.test_x::passing": {"outcome": "passed"},
        "tests.test_x::fixture_error": {"outcome": "error"},
        "tests.test_x::another_pass": {"outcome": "passed"},
        "tests.test_y::passing": {"outcome": "passed"},
    }
    result = _outcomes_by_test_file({"sha": records}, ["tests/test_x.py", "tests/test_y.py"])
    assert set(result["sha"]) == {"tests/test_y.py"}


@pytest.mark.parametrize("has_error", [False, True])
def test_collection_preserves_quoted_arguments_and_rejects_setup_error_labels(tmp_path, monkeypatch, has_error):
    repo = make_repository(tmp_path)
    calls = []

    def run(args, cwd, timeout):
        calls.append(args)
        junit = next((arg.split("=", 1)[1] for arg in args if arg.startswith("--junitxml=")), None)
        if junit:
            state = "<error/>" if has_error else "<skipped/>"
            Path(junit).write_text(f"<testsuite><testcase classname='tests.test_maths' name='test_add'>{state}</testcase></testsuite>", encoding="utf-8")
        return subprocess.CompletedProcess(args, int(has_error and bool(junit)), "", "")

    monkeypatch.setattr(collector, "_run", run)
    output = tmp_path / "outcomes.json"
    summary = collector.collect_outcomes(repo, 1, output, '-m pip install "a wheel.whl"', '-m pytest -k "some test"')
    assert calls[1][-1] == "a wheel.whl"
    assert "some test" in calls[2]
    if has_error:
        assert len(summary["collection_failures"]) == 1
        assert not summary["completed_commits"]
    else:
        values = json.loads(output.read_text())
        assert next(iter(next(iter(values.values())).values()))["outcome"] == "skipped"
