"""Historical commit-test datasets and leakage-safe feature construction.

Includes prior changed-line coverage enrichment.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .change_analyser import build_change_report
from .git_analyser import commit_details, history, resolve_commit
from .utils import run_command

TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tokens(message: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(message) if len(token) > 2}


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def load_outcomes(path: Path | None) -> dict[str, dict[str, dict[str, Any]]]:
    """Load manually collected or CI-derived test outcomes, if supplied.

    Expected JSON shape:
    {"<commit sha>": {"tests/test_x.py": {"outcome": "passed|failed", "duration_seconds": 1.2}}}
    """
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Outcome JSON must be an object keyed by commit SHA.")
    return raw


def load_coverage_mapping(path: Path | None) -> dict[str, Any]:
    """Load coverage mapping JSON from the coverage collector."""
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def compute_coverage_for_changed_code(
    coverage_mapping: dict[str, Any],
    changed_files: list[dict[str, Any]] | list[str],
) -> dict[str, float]:
    """Compute coverage fraction for each test file against changed files.

    Returns dict mapping test_file -> fraction of changed source files covered (0.0 to 1.0).
    """
    coverages = coverage_mapping.get("coverage_mappings", {})
    results: dict[str, float] = {}

    # Handle both list of dicts (from change_analyser) and list of strings
    if changed_files and isinstance(changed_files[0], dict):
        changed_sources = {record["path"] for record in changed_files if record["path"].endswith(".py")}
    else:
        changed_sources = {path for path in changed_files if path.endswith(".py")}

    for test_file, cov_map in coverages.items():
        covered = sum(1 for src in changed_sources if src in cov_map)
        total = len(changed_sources)
        results[test_file] = covered / total if total > 0 else 0.0

    return results


def _outcomes_by_test_file(
    raw_outcomes: dict[str, dict[str, dict[str, Any]]], test_files: list[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate pytest node IDs (``pkg.test_x::test_y``) to test-file rows."""
    known = set(test_files)
    normalised: dict[str, dict[str, dict[str, Any]]] = {}
    for sha, outcomes in raw_outcomes.items():
        aggregate: dict[str, dict[str, Any]] = {}
        errored: set[str] = set()
        for raw_name, record in outcomes.items():
            base = raw_name.split("::", maxsplit=1)[0].replace("\\", "/")
            candidates = [base]
            if not base.endswith(".py"):
                candidates.append(base.replace(".", "/") + ".py")
                parts = base.split(".")
                candidates.extend("/".join(parts[:end]) + ".py" for end in range(len(parts)-1, 0, -1))
            test_file = next((candidate for candidate in candidates if candidate in known), None)
            if test_file is None:
                continue
            if record.get("outcome") == "error":
                errored.add(test_file)
                aggregate.pop(test_file, None)
            if test_file in errored or record.get("outcome") not in {"passed", "failed"}:
                continue
            current = aggregate.setdefault(test_file, {"outcome": "passed", "duration_seconds": 0.0})
            if str(record.get("outcome")) == "failed":
                current["outcome"] = "failed"
            duration = record.get("duration_seconds")
            if isinstance(duration, (int, float)):
                current["duration_seconds"] += float(duration)
        normalised[sha] = aggregate
    return normalised


def temporal_split(commits_oldest_first: list[str], train_ratio: float = 0.6, validation_ratio: float = 0.2) -> dict[str, str]:
    if not 0 < train_ratio < 1 or not 0 <= validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must be between 0 and 1 and leave data for testing.")
    total = len(commits_oldest_first)
    if total == 0:
        return {}
    if total == 1:
        return {commits_oldest_first[0]: "train"}
    if total == 2:
        return {commits_oldest_first[0]: "train", commits_oldest_first[1]: "test"}
    train_end = min(max(1, int(total * train_ratio)), total - 2)
    validation_end = min(max(train_end + 1, int(total * (train_ratio + validation_ratio))), total - 1)
    return {
        sha: "train" if index < train_end else "validation" if index < validation_end else "test"
        for index, sha in enumerate(commits_oldest_first)
    }


def _outcome(record: dict[str, Any] | None) -> int | None:
    value = str((record or {}).get("outcome", "")).lower()
    return 1 if value == "failed" else 0 if value == "passed" else None


def build_historical_dataset(
    repo_path: Path,
    history_limit: int,
    outcomes_path: Path | None = None,
    coverage_path: Path | None = None,
    train_ratio: float = 0.6,
    validation_ratio: float = 0.2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct commit-test rows in time order without using future information."""
    from .git_snapshot import python_snapshot

    if not isinstance(history_limit, int) or history_limit < 1:
        raise ValueError("Dataset history limit must be a positive integer")
    commit_shas = list(reversed(run_command(
        ["git", "rev-list", "--first-parent", f"--max-count={history_limit}", "HEAD"], cwd=repo_path
    ).splitlines()))
    commits = [{"sha": sha} for sha in commit_shas]
    split_by_sha = temporal_split(commit_shas, train_ratio, validation_ratio)
    raw_outcomes = load_outcomes(outcomes_path)
    coverage_mapping = load_coverage_mapping(coverage_path)

    cochange_counts: dict[tuple[str, str], int] = defaultdict(int)
    file_change_counts: dict[str, int] = defaultdict(int)
    test_outcome_history: dict[str, list[int]] = defaultdict(list)
    test_duration_history: dict[str, list[float]] = defaultdict(list)
    failed_contexts: dict[str, list[tuple[set[str], set[str]]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    observed_tests: set[str] = set()

    for commit_index, entry in enumerate(commits):
        sha = str(entry["sha"])
        sources, tests, graph = python_snapshot(repo_path, sha)
        observed_tests.update(tests)
        outcomes = _outcomes_by_test_file({sha: raw_outcomes.get(sha, {})}, tests)
        details = commit_details(repo_path, sha)
        change = build_change_report(repo_path, sha, sources, tests, graph)
        changed_files = [record["path"] for record in change["changed_files"]]
        changed_source_files = [path for path in changed_files if path in sources]
        changed_test_files = {path for path in changed_files if path in tests}
        changed_set = set(changed_source_files)
        changed_message_tokens = _tokens(str(details["message"]))
        depths = change["dependency_depth"]
        direct_tests = set(change["directly_affected_tests"])
        indirect_tests = set(change["indirectly_affected_tests"])

        # Compute coverage fractions for this commit's changed files
        # Using historical coverage mapping (from prior successful runs)
        from .selector import _prior_coverage
        _, coverage_fractions, _ = _prior_coverage(repo_path, sha, coverage_mapping)

        for test in tests:
            current_result = outcomes.get(sha, {}).get(test)
            past_outcomes = test_outcome_history[test]
            past_durations = test_duration_history[test]
            similar_failures = sum(
                1 for source_set, message_tokens in failed_contexts[test]
                if source_set & changed_set and _jaccard(message_tokens, changed_message_tokens) > 0
            )
            max_similarity = max(
                (_jaccard(message_tokens, changed_message_tokens) for _, message_tokens in failed_contexts[test]),
                default=0.0,
            )
            dependency_depth = depths.get(test)
            rows.append({
                "commit_sha": sha,
                "commit_index": commit_index,
                "committed_at": details["authored_at"],
                "split": split_by_sha[sha],
                "test_file": test,
                "changed_source_file_count": len(changed_source_files),
                "test_imports_changed_file": int(test in direct_tests and dependency_depth == 1),
                "test_is_direct_candidate": int(test in direct_tests),
                "test_is_indirect_candidate": int(test in indirect_tests),
                "dependency_distance": dependency_depth if dependency_depth is not None else -1,
                "historical_cochange_frequency": sum(cochange_counts[(source, test)] for source in changed_source_files),
                "historical_similar_change_failures": similar_failures,
                "recent_failure_rate": round(sum(past_outcomes[-20:]) / len(past_outcomes[-20:]), 6) if past_outcomes else None,
                "expected_test_duration_seconds": round(mean(past_durations), 6) if past_durations else None,
                "changed_file_history_count": sum(file_change_counts[source] for source in changed_source_files),
                "commit_message_similarity_to_prior_failure": round(max_similarity, 6),
                "is_newly_added_file": int(any(record["status"] == "A" and record["path"] in changed_set for record in change["changed_files"])),
                "has_historical_test_data": int(bool(past_outcomes)),
                "coverage_for_changed_code": coverage_fractions.get(test),
                "label_test_failed": _outcome(current_result),
                "label_available": int(_outcome(current_result) is not None),
            })

        # Only after producing rows do we update history. This prevents temporal leakage.
        for source in changed_source_files:
            file_change_counts[source] += 1
        for source in changed_source_files:
            for test in changed_test_files:
                cochange_counts[(source, test)] += 1
        for test, outcome_record in outcomes.get(sha, {}).items():
            outcome = _outcome(outcome_record)
            if outcome is None:
                continue
            test_outcome_history[test].append(outcome)
            duration = outcome_record.get("duration_seconds")
            if isinstance(duration, (int, float)) and duration >= 0:
                test_duration_history[test].append(float(duration))
            if outcome == 1:
                failed_contexts[test].append((changed_set, changed_message_tokens))

    labelled_rows = sum(row["label_available"] for row in rows)
    coverage_populated = sum(1 for row in rows if row["coverage_for_changed_code"] is not None)
    summary = {
        "schema_version": "dataset-v1",
        "repository": str(repo_path),
        "history_commit_count": len(commits),
        "test_file_count": len(observed_tests),
        "history_scope": "first_parent_ancestry",
        "row_count": len(rows),
        "labelled_row_count": labelled_rows,
        "coverage_populated_row_count": coverage_populated,
        "fallback_mode": labelled_rows == 0,
        "fallback_reason": "No historical test outcomes were supplied; later selection must use dependency and coverage evidence only." if labelled_rows == 0 else None,
        "split_counts": {split: sum(1 for sha in commit_shas if split_by_sha[sha] == split) for split in ("train", "validation", "test")},
        "outcomes_source": str(outcomes_path) if outcomes_path else None,
        "coverage_source": str(coverage_path) if coverage_path else None,
        "temporal_guarantee": "Each row uses only outcomes, co-change history, and coverage evidence from commits older than that row's commit.",
    }
    return rows, summary


def write_dataset(rows: list[dict[str, Any]], summary: dict[str, Any], csv_path: Path, summary_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def build_commit_feature_rows(
    repo_path: Path,
    revision: str = "HEAD",
    coverage_mapping: dict[str, Any] | None = None,
    history_outcomes: dict[str, dict[str, dict[str, Any]]] | None = None,
    history_limit: int = 100,
) -> list[dict[str, Any]]:
    """Build leakage-safe feature rows for a single target revision on the fly."""
    from .git_snapshot import python_snapshot
    sources, tests, graph = python_snapshot(repo_path, revision)
    if not tests:
        return []

    resolved_sha = resolve_commit(repo_path, revision)
    details = commit_details(repo_path, resolved_sha)
    change = build_change_report(repo_path, resolved_sha, sources, tests, graph)

    changed_files = [record["path"] for record in change["changed_files"]]
    changed_source_files = [path for path in changed_files if path in sources]
    changed_set = set(changed_source_files)
    _tokens(str(details["message"]))
    depths = change["dependency_depth"]
    direct_tests = set(change["directly_affected_tests"])
    indirect_tests = set(change["indirectly_affected_tests"])

    # Compute historical co-change and file-change counts strictly from commits
    # older than resolved_sha (never including resolved_sha itself).
    cochange_counts: dict[tuple[str, str], int] = defaultdict(int)
    file_change_counts: dict[str, int] = defaultdict(int)
    prior_commits = history(repo_path, history_limit + 1, resolved_sha)
    ancestor_shas = {str(entry["sha"]) for entry in prior_commits if entry["sha"] != resolved_sha}
    seen_target = False
    for entry in prior_commits:
        entry_sha = str(entry["sha"])
        if entry_sha == resolved_sha:
            seen_target = True
            continue
        if not seen_target and prior_commits and str(prior_commits[0]["sha"]) == resolved_sha:
            continue
        entry_changed = set(entry.get("changed_files", []))
        entry_sources = [p for p in entry_changed if p in changed_set]
        entry_tests = [p for p in entry_changed if p in tests]
        for src in entry_sources:
            file_change_counts[src] += 1
            for tst in entry_tests:
                cochange_counts[(src, tst)] += 1

    # Aggregate historical test outcomes excluding resolved_sha to prevent leakage.
    normalised_outcomes = _outcomes_by_test_file(history_outcomes or {}, tests)
    test_outcome_history: dict[str, list[int]] = defaultdict(list)
    test_duration_history: dict[str, list[float]] = defaultdict(list)
    for entry in reversed(prior_commits):
        sha = str(entry["sha"])
        test_map = normalised_outcomes.get(sha, {})
        if sha not in ancestor_shas:
            continue
        for test_file, rec in test_map.items():
            out = _outcome(rec)
            if out is not None:
                test_outcome_history[test_file].append(out)
            dur = rec.get("duration_seconds")
            if isinstance(dur, (int, float)) and dur >= 0:
                test_duration_history[test_file].append(float(dur))

    from .selector import _prior_coverage
    _, coverage_fractions, _ = _prior_coverage(repo_path, resolved_sha, coverage_mapping)

    rows: list[dict[str, Any]] = []
    for test in tests:
        past_outcomes = test_outcome_history[test]
        past_durations = test_duration_history[test]
        dependency_depth = depths.get(test)
        rows.append({
            "commit_sha": resolved_sha,
            "committed_at": details["authored_at"],
            "test_file": test,
            "changed_source_file_count": len(changed_source_files),
            "test_imports_changed_file": int(test in direct_tests and dependency_depth == 1),
            "test_is_direct_candidate": int(test in direct_tests),
            "test_is_indirect_candidate": int(test in indirect_tests),
            "dependency_distance": dependency_depth if dependency_depth is not None else -1,
            "historical_cochange_frequency": sum(cochange_counts[(src, test)] for src in changed_source_files),
            "historical_similar_change_failures": 0,
            "recent_failure_rate": round(sum(past_outcomes[-20:]) / len(past_outcomes[-20:]), 6) if past_outcomes else None,
            "expected_test_duration_seconds": round(mean(past_durations), 6) if past_durations else None,
            "changed_file_history_count": sum(file_change_counts[src] for src in changed_source_files),
            "commit_message_similarity_to_prior_failure": 0.0,
            "is_newly_added_file": int(any(record["status"] == "A" and record["path"] in changed_set for record in change["changed_files"])),
            "has_historical_test_data": int(bool(past_outcomes)),
            "historical_outcome_count": len(past_outcomes),
            "coverage_for_changed_code": coverage_fractions.get(test),
        })
    return rows


