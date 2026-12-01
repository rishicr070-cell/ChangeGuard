"""Measured selected/full-suite comparisons with honest incomplete-run handling."""
import html
import json
import math

from .feature_builder import _outcomes_by_test_file
from .git_analyser import history, resolve_commit
from .runner import collect_inventory, execution_workspace, full_suite, run_plan, validate_plan
from .utils import ChangeGuardError, write_json


def compare_runs(selected, full):
    disagreements = sorted(name for name in selected["outcomes"] if name in full["outcomes"] and selected["outcomes"][name]["outcome"] != full["outcomes"][name]["outcome"])
    absent = sorted(set(selected["outcomes"]) - set(full["outcomes"]))
    invalid = []
    if not full.get("valid_completed_run"):
        invalid.append("Full-suite reference did not complete validly")
    if selected.get("stop_reason") == "pytest_infrastructure_or_collection_error" or any(r["outcome"] == "error" for run in (selected, full) for r in run["outcomes"].values()):
        invalid.append("Selected or full run contains collection/infrastructure errors")
    if disagreements or absent:
        invalid.append("Paired runs have inconsistent outcomes or test identities")
    if any(not math.isfinite(run.get("wall_time_seconds", -1)) or run.get("wall_time_seconds", -1) < 0 for run in (selected, full)):
        invalid.append("Invalid measured runtime")
    completed = not invalid
    failures = {name for name, result in full["outcomes"].items() if result["outcome"] == "failed"} if completed else set()
    selected_failures = {name for name, result in selected["outcomes"].items() if result["outcome"] == "failed"}
    detected = failures & selected_failures
    full_test_ids = {name for name, result in full["outcomes"].items() if result["outcome"] in {"passed", "failed"}}
    selected_ids = {name for name, result in selected["outcomes"].items() if result["outcome"] in {"passed", "failed"}} & full_test_ids
    return {"comparison_valid": completed,
        "invalid_reasons": invalid,
        "regression_recall": len(detected)/len(failures) if completed and failures else None,
        "detected_failing_tests": sorted(detected) if completed else None,
        "missed_regression_failures": sorted(failures-detected) if completed else None,
        "full_failing_test_count": len(failures) if completed else None,
        "faulty_change_detected": bool(detected) if completed and failures else None,
        "full_test_count": len(full_test_ids) if completed else None,
        "selected_completed_test_count": len(selected_ids),
        "percentage_tests_selected": 100*len(selected_ids)/len(full_test_ids) if completed and full_test_ids else None,
        "test_reduction": 1-len(selected_ids)/len(full_test_ids) if completed and full_test_ids else None,
        "time_saved_seconds": full["wall_time_seconds"]-selected["wall_time_seconds"] if completed else None,
        "time_saved_fraction": 1-selected["wall_time_seconds"]/full["wall_time_seconds"] if completed and full["wall_time_seconds"] > 0 else None,
        "outcome_disagreements": disagreements,
        "selected_test_ids_absent_from_full_suite": absent,
        "selected_failures_absent_from_full_suite": sorted(selected_failures-set(full["outcomes"])),
        "metric_note": "Observed assertion-failure detection, not proof of newly introduced regressions. Ordering, flakiness and environment can affect paired runs. Incomplete full runs yield unavailable metrics."}


def aggregate_comparisons(reports):
    keys = [(report.get("repository"), report.get("commit_sha")) for report in reports]
    if any(not repo or not sha for repo, sha in keys) or len(keys) != len(set(keys)):
        raise ValueError("Aggregate one report per repository/commit for a single selection strategy")
    faulty = [r["comparison"] for r in reports if r.get("comparison", {}).get("comparison_valid") and r["comparison"].get("full_failing_test_count", 0) > 0]
    return {"faulty_changes": len(faulty), "faulty_change_recall": sum(bool(r["faulty_change_detected"]) for r in faulty)/len(faulty) if faulty else None}


def run_execution(repo, revision, recommendation, output, budget_seconds=None,
        compare_full=False, full_timeout=300, setup_timeout=300,
        install_command="-m pip install -e . pytest", test_command="-m pytest",
        python_executable=None, outcomes_path=None, adaptive=True, preserve_order=False):
    sha = resolve_commit(repo, revision)
    plan = validate_plan(repo, sha, recommendation)
    budget = recommendation.get("budget_seconds") if budget_seconds is None else budget_seconds
    if budget is None:
        raise ValueError("Execution requires a budget")
    budget = float(budget)
    if not math.isfinite(budget) or budget < 0 or any(not math.isfinite(value) or value <= 0 for value in (full_timeout, setup_timeout)):
        raise ValueError("Budgets must be finite/nonnegative; setup/full-suite timeouts must be finite/positive")
    samples = {}
    if outcomes_path:
        raw = json.loads(outcomes_path.read_text(encoding="utf-8"))
        normalised = _outcomes_by_test_file(raw, [r["test_file"] for r in plan])
        for entry in reversed(history(repo, 100, sha)[1:]):
            for test, result in normalised.get(str(entry["sha"]), {}).items():
                samples.setdefault(test, []).append(result.get("duration_seconds", 0))
    report = {"commit_sha": sha, "repository": str(repo.resolve()), "selected_plan": plan,
        "execution_granularity": "test_file", "warnings": ["Setup time is reported separately and excluded from the execution budget.",
        "Each file runs in a separate pytest process; this startup/isolation overhead is included in measured selected time."]}
    with execution_workspace(repo, sha, install_command, setup_timeout, python_executable) as (checkout, python, root, metadata):
        inventory = collect_inventory(checkout, python, root, test_command, setup_timeout)
        metadata["collection_wall_time_seconds"] = inventory["wall_time_seconds"]
        metadata["setup_wall_time_seconds"] += inventory["wall_time_seconds"]
        report["test_inventory"] = inventory
        active = set(inventory["files"])
        report["excluded_plan_files"] = [r["test_file"] for r in plan if r["test_file"] not in active]
        if report["excluded_plan_files"]:
            report["warnings"].append(f"Excluded {len(report['excluded_plan_files'])} planned file(s): the configured pytest command collected no active cases from them. See excluded_plan_files.")
        runnable = [r for r in plan if r["test_file"] in active]
        report["selected_environment"] = metadata
        report["selected_run"] = run_plan(checkout, python, root, runnable, budget, test_command, samples, adaptive, preserve_order)
        if plan and not runnable:
            report["selected_run"]["stop_reason"] = "no_runnable_tests_collected"
    write_json(output, report)  # Keep the selected results if a later full-suite setup fails.
    if compare_full:
        try:
            with execution_workspace(repo, sha, install_command, setup_timeout, python_executable) as (checkout, python, root, metadata):
                report["full_environment"] = metadata
                report["full_run"] = full_suite(checkout, python, root, full_timeout, test_command)
        except (ChangeGuardError, OSError) as exc:
            report["full_run"] = {"valid_completed_run": False, "outcomes": {}, "wall_time_seconds": 0., "setup_error": str(exc)}
        report["comparison"] = compare_runs(report["selected_run"], report["full_run"])
    html_path = output.with_suffix(".html")
    report["report_path"] = str(output)
    report["html_report_path"] = str(html_path)
    write_json(output, report)
    metrics = report.get("comparison", {})
    summary = {"commit": sha, "stop_reason": report["selected_run"]["stop_reason"],
        "execution_seconds": report["selected_run"]["wall_time_seconds"],
        "budget_seconds": report["selected_run"]["budget_seconds"], **metrics}
    rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v) if v is not None else 'Unavailable')}</td></tr>" for k, v in summary.items())
    html_path.write_text("<!doctype html><html><meta charset='utf-8'><title>ChangeGuard execution</title>"
        "<style>body{font:15px system-ui;max-width:1000px;margin:40px auto}table{border-collapse:collapse}th,td{padding:10px;border:1px solid #ccc;text-align:left}</style>"
        f"<h1>ChangeGuard measured execution</h1><p>Observed results; no guaranteed regression detection.</p><table>{rows}</table></html>", encoding="utf-8")
    report["report_path"] = str(output)
    report["html_report_path"] = str(html_path)
    return report

