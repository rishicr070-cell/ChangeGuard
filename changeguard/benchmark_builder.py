"""Build provenance-labelled cross-project rows from SWE-bench-style tasks."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, deque
from pathlib import Path
from typing import Any

from .benchmark_ingester import _list, _test_file
from .dependency_analyser import infer_test_relationships
from .git_snapshot import python_snapshot
from .repo_analyser import open_repository
from .utils import run_command

PATCH_PATH = re.compile(r"^diff --git a/(.*?) b/(.*?)$", re.MULTILINE)


def export_swe_bench_lite(destination: Path, limit_per_repository: int = 5) -> dict[str, Any]:
    """Download a bounded SWE-bench Lite JSONL export with no hidden filtering."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ValueError("Install the optional 'datasets' package to download SWE-bench Lite.") from exc
    dataset = load_dataset("SWE-bench/SWE-bench_Lite", split="test")
    by_repo: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for record in dataset:
        repo = str(record["repo"])
        if by_repo.get(repo, 0) >= limit_per_repository:
            continue
        selected.append(dict(record))
        by_repo[repo] = by_repo.get(repo, 0) + 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(record) + "\n" for record in selected), encoding="utf-8")
    return {"records": len(selected), "repositories": len(by_repo), "path": str(destination), "limit_per_repository": limit_per_repository}


def _changed_source_files(patch: str, source_files: list[str]) -> list[str]:
    paths = {new_path for _, new_path in PATCH_PATH.findall(patch)}
    return sorted(paths & set(source_files))


def _resolve_test_node(node: str, test_files: list[str], symbols: dict | None = None) -> str | None:
    """Resolve both pytest paths and SWE-bench unittest-style identifiers."""
    direct = _test_file(node)
    if direct in set(test_files):
        return direct
    match = re.search(r"\(([^)]+)\)", node)
    if not match:
        candidates = (symbols or {}).get(node, set())
        if len(candidates) == 1:
            return next(iter(candidates))
        return None
    module_parts = match.group(1).split(".")[:-1]  # remove class name
    module = ".".join(module_parts)
    for test in test_files:
        dotted = test.removesuffix(".py").replace("/", ".")
        without_tests = dotted.removeprefix("tests.")
        if any(module == prefix or module.startswith(prefix + ".") for prefix in (dotted, without_tests)):
            return test
    return None


def _impact_distances(changed: list[str], graph: dict[str, list[str]]) -> dict[str, int]:
    reverse: dict[str, list[str]] = {node: [] for node in graph}
    for importer, imports in graph.items():
        for imported in imports:
            reverse.setdefault(imported, []).append(importer)
    distances: dict[str, int] = {}
    queue: deque[tuple[str, int]] = deque((path, 0) for path in changed if path in graph)
    seen = set(changed)
    while queue:
        node, depth = queue.popleft()
        for dependent in reverse.get(node, []):
            if dependent not in seen:
                seen.add(dependent)
                distances[dependent] = depth + 1
                queue.append((dependent, depth + 1))
    return distances


def _git_history_signals(
    repository: Path, revision: str, changed: list[str], test_files: list[str], history_limit: int = 50,
) -> tuple[int, dict[str, int]]:
    """Return leakage-safe file history signals from commits before ``revision``.

    SWE-bench supplies the bug-fix patch and labelled tests, but not prior CI
    outcomes.  Git history still tells us whether a test has tended to evolve
    alongside the source files in the new patch.  The ``revision^`` range is
    deliberate: neither the task's base commit nor its fix can leak into these
    features.
    """
    if not changed or not test_files:
        return 0, dict.fromkeys(test_files, 0)
    try:
        output = run_command(
            [
                "git", "log", "--max-count", str(history_limit), "--format=__CG__%H%x1f%s",
                "--name-only", f"{revision}^",
            ],
            cwd=repository,
        )
    except Exception:
        return 0, dict.fromkeys(test_files, 0)

    commits: list[set[str]] = []
    current: set[str] | None = None
    for line in output.splitlines():
        if line.startswith("__CG__"):
            if current is not None:
                commits.append(current)
            current = set()
        elif current is not None and line.strip():
            current.add(line.strip())
    if current is not None:
        commits.append(current)

    file_changes: Counter[str] = Counter(path for paths in commits for path in paths)
    changed_file_history_count = sum(file_changes[source] for source in changed)
    cochange_by_test = {
        test: sum(1 for paths in commits if test in paths and any(source in paths for source in changed))
        for test in test_files
    }
    return changed_file_history_count, cochange_by_test


def _checkout(repo_path: Path, revision: str, worktree: Path) -> None:
    run_command(["git", "worktree", "add", "--detach", str(worktree), revision], cwd=repo_path)


def build_swe_bench_dataset(records_path: Path, repositories_dir: Path, destination: Path) -> dict[str, Any]:
    """Create rows from known F2P/P2P benchmark tests and corresponding patches.

    This data is benchmark supervision. It is intentionally kept separate from
    local CI outcomes in reports and downstream claims.
    """
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    temp_root = Path(tempfile.mkdtemp(prefix="changeguard-swebench-"))
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    cache_dir = destination.with_suffix(".tasks")
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress_path = destination.with_suffix(".progress.json")
    try:
        for index, record in enumerate(records):
            cache_key = hashlib.sha256(("features-v2:" + json.dumps(record, sort_keys=True)).encode()).hexdigest()
            cache_path = cache_dir / f"{cache_key}.json"
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached:
                    rows.extend(cached)
                    continue
            row_start = len(rows)
            repo_name = str(record["repo"])
            repository = None
            worktree = None
            try:
                repository = open_repository(f"https://github.com/{repo_name}.git")
                sources, tests, graph, symbols = python_snapshot(repository.path, str(record["base_commit"]), include_test_symbols=True)
                changed = _changed_source_files(str(record.get("patch", "")), sources)
                distances = _impact_distances(changed, graph)
                links = infer_test_relationships(sources, tests, graph)
                failing = {node: path for node in _list(record.get("FAIL_TO_PASS")) if (path := _resolve_test_node(node, tests, symbols))}
                passing = {node: path for node in _list(record.get("PASS_TO_PASS")) if (path := _resolve_test_node(node, tests, symbols))}
                changed_file_history_count, cochange_by_test = _git_history_signals(
                    repository.path, str(record["base_commit"]), changed, list(set(failing.values()) | set(passing.values())),
                )
                # Benchmarks label individual test cases. Preserve that granularity
                # even when several labelled cases live in the same test file.
                for test_id in sorted(set(failing) | set(passing)):
                    test = failing.get(test_id) or passing[test_id]
                    depth = distances.get(test)
                    direct_link = any(link["source_file"] in changed for link in links.get(test, []))
                    rows.append({
                        "commit_sha": str(record["base_commit"]),
                        "task_id": str(record["instance_id"]),
                        "repository_id": repo_name,
                        "committed_at": str(record.get("created_at", "")),
                        "split": "benchmark",
                        "test_file": test,
                        "test_id": test_id,
                        "changed_source_file_count": len(changed),
                        "test_imports_changed_file": int(direct_link and depth == 1),
                        "test_is_direct_candidate": int(direct_link or depth == 1),
                        "test_is_indirect_candidate": int(depth is not None and depth > 1),
                        "dependency_distance": depth if depth is not None else -1,
                        "historical_cochange_frequency": cochange_by_test.get(test, 0),
                        "historical_similar_change_failures": None,
                        "recent_failure_rate": None,
                        "expected_test_duration_seconds": None,
                        "changed_file_history_count": changed_file_history_count,
                        "commit_message_similarity_to_prior_failure": None,
                        "is_newly_added_file": 0,
                        "has_historical_test_data": 0,
                        "coverage_for_changed_code": None,
                        "label_test_failed": int(test_id in failing),
                        "label_available": 1,
                        "label_provenance": "swe_bench_fail_to_pass" if test_id in failing else "swe_bench_pass_to_pass",
                    })
                cache_path.write_text(json.dumps(rows[row_start:]), encoding="utf-8")
            except Exception as exc:  # Records may reference unavailable commits or unsupported projects.
                skipped.append({"task_id": str(record.get("instance_id", index)), "reason": str(exc)})
            finally:
                if repository is not None and worktree is not None and worktree.exists():
                    with contextlib.suppress(Exception):
                        run_command(["git", "worktree", "remove", "--force", str(worktree)], cwd=repository.path)
                progress_path.write_text(json.dumps({
                    "processed_records": index + 1, "total_records": len(records),
                    "row_count": len(rows), "skipped_tasks": skipped,
                }, indent=2), encoding="utf-8")
                print(f"[benchmark {index + 1}/{len(records)}] {record.get('instance_id')}: {len(rows)-row_start} rows", flush=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            with destination.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        summary = {"input_task_count": len(records), "row_count": len(rows), "positive_row_count": sum(row["label_test_failed"] for row in rows), "task_count": len({row["task_id"] for row in rows}), "repository_count": len({row["repository_id"] for row in rows}), "zero_label_task_count": sum(not json.loads(path.read_text(encoding="utf-8")) for path in cache_dir.glob('*.json')), "skipped_tasks": skipped, "provenance": "SWE-bench Lite fail-to-pass/pass-to-pass annotations"}
        destination.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        return summary
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
