"""Collect per-test coverage mappings using pytest-cov/coverage.py.

This module executes a repository's tests with coverage instrumentation and
produces a mapping from test files to the set of source lines they executed.
It is deliberately opt-in and only runs when invoked via the CLI.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .git_analyser import resolve_commit
from .runner import execute_process
from .test_discovery import discover
from .utils import ChangeGuardError, run_command


@dataclass(frozen=True)
class CoverageMapping:
    """Per-test coverage mapping for a single commit."""
    commit_sha: str
    test_file: str
    covered_lines: dict[str, set[int]]  # source_file -> set of line numbers
    duration_seconds: float


def _python_in_venv(venv_path: Path) -> Path:
    return venv_path / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def context_coverage(files_data: dict, repo_path: Path) -> dict:
    """Extract observed test contexts; empty shared/import contexts are excluded."""
    result: dict = {}
    for file_path, data in files_data.items():
        relative = Path(file_path).relative_to(repo_path).as_posix() if Path(file_path).is_absolute() else file_path.replace("\\", "/")
        for line, contexts in data.get("contexts", {}).items():
            for context in contexts:
                node = context.split("|", 1)[0]
                if "::" in node:
                    test_file = node.split("::", 1)[0].replace("\\", "/")
                    result.setdefault(test_file, {}).setdefault(relative, set()).add(int(line))
    return result


def _run_with_coverage(
    repo_path: Path,
    venv_path: Path,
    test_command: str,
    timeout_seconds: int,
    context_granularity: str = "file",
) -> tuple[dict[str, dict[str, set[int]]], dict[str, float], dict[str, str]]:
    """Run pytest with coverage and parse per-test coverage data.

    Returns:
        - test_file -> {source_file -> set of covered line numbers}
        - test_file -> duration_seconds
        - test_file -> raw pytest nodeid (for debugging)
    """
    python = _python_in_venv(venv_path)
    coverage_dir = venv_path / "coverage_data"
    coverage_dir.mkdir(exist_ok=True)

    # Use pytest-cov with --cov-append and per-test data
    # We run pytest once with --cov and --cov-report=annotate to get per-test coverage
    # But the most reliable way is to use coverage.py's JSON API
    junit = repo_path / "changeguard-junit.xml"
    coverage_json = coverage_dir / "coverage.json"

    # Run pytest with coverage
    cmd = [
        str(python), "-m", "pytest",
        f"--junitxml={junit}",
        "--cov=.",
        "--cov-fail-under=0",
        f"--cov-report=json:{coverage_json}",
        "--cov-context=test",
        *shlex.split(test_command)[2:],
    ]
    environment = None
    if context_granularity == "file":
        plugin = coverage_dir / "changeguard_file_context.py"
        plugin.write_text(Path(__file__).with_name("file_coverage_plugin.py").read_text(encoding="utf-8"), encoding="utf-8")
        cmd.remove("--cov-context=test")
        if (repo_path / "src").is_dir():
            cmd[cmd.index("--cov=.")] = "--cov=src"
        cmd.extend(["-p", "changeguard_file_context"])
        environment = {**os.environ, "PYTHONPATH": str(coverage_dir) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    elif context_granularity != "test":
        raise ValueError("Coverage contexts must be test or file")

    print("[coverage] Running pytest with coverage (single pass)...", flush=True)
    start = time.perf_counter()
    process = execute_process(cmd, repo_path, timeout_seconds, coverage_dir / "pytest.log", env=environment)
    if process["timed_out"]:
        raise ChangeGuardError(f"Coverage collection exceeded {timeout_seconds}s; its process tree was stopped. {process['log_tail']}")
    result = subprocess.CompletedProcess(cmd, process["exit_code"], process["log_tail"], "")
    time.perf_counter() - start

    # Parse JUnit for durations and outcomes
    test_durations: dict[str, float] = {}
    test_nodeids: dict[str, str] = {}
    from .outcome_collector import parse_junit_xml
    try:
        raw_durations = parse_junit_xml(junit)
    except (ET.ParseError, ValueError) as exc:
        raise ChangeGuardError("Coverage pytest produced incomplete or invalid JUnit evidence") from exc
    if not raw_durations:
        raise ChangeGuardError("Coverage pytest did not produce completed JUnit test cases")
    if any(record["outcome"] == "error" for record in raw_durations.values()):
        raise ChangeGuardError("Coverage pytest reported setup/teardown errors; mapping rejected")
    if result.returncode == 1 and not any(record["outcome"] == "failed" for record in raw_durations.values()):
        raise ChangeGuardError("Coverage pytest exited unsuccessfully without completed assertion-failure evidence")
    from .feature_builder import _outcomes_by_test_file
    _, discovered_tests = discover(repo_path)
    normalised = _outcomes_by_test_file({"coverage": raw_durations}, discovered_tests).get("coverage", {})
    test_durations = {path: record["duration_seconds"] for path, record in normalised.items()}

    if result.returncode not in (0, 1):
        raise ChangeGuardError((result.stderr or result.stdout)[-2000:])
    export = subprocess.run(
        [str(python), "-m", "coverage", "json", "--show-contexts", "--fail-under=0", "-o", str(coverage_json)],
        cwd=repo_path, capture_output=True, text=True, timeout=timeout_seconds,
    )
    if export.returncode:
        raise ChangeGuardError(export.stderr or "Coverage context export failed")

    # Attribute only lines with an observed pytest execution context. Shared
    # setup/import coverage (empty context) must not be assigned to every test.
    # Note: coverage.py JSON doesn't give per-test breakdown by default
    # We need a different approach for per-test coverage
    covered_lines_by_test: dict[str, dict[str, set[int]]] = {}

    # For true per-test coverage, we need to run each test individually
    # or use coverage.py's --cov-context=test which requires coverage.py 6.0+
    # For now, we'll use a simpler approach: run pytest with --cov-context=test
    # and parse the coverage data

    if coverage_json.exists():
        try:
            cov_data = json.loads(coverage_json.read_text(encoding="utf-8"))
            files_data = cov_data.get("files", {})
            # This gives us file-level coverage, not per-test
            # We'll store it as a fallback
            covered_lines_by_test = context_coverage(files_data, repo_path)
        except (ValueError, OSError) as exc:
            raise ChangeGuardError(f"Invalid coverage context data: {exc}") from exc

    return covered_lines_by_test, test_durations, test_nodeids


def _run_individual_tests_with_coverage(
    repo_path: Path,
    venv_path: Path,
    test_files: list[str],
    timeout_seconds: int,
) -> tuple[dict[str, dict[str, set[int]]], dict[str, float]]:
    """Run each test file individually with coverage for true per-test mapping.

    This is slower but gives accurate per-test coverage data.
    """
    python = _python_in_venv(venv_path)
    covered_lines_by_test: dict[str, dict[str, set[int]]] = {}
    test_durations: dict[str, float] = {}

    total_tests = len(test_files)
    for idx, test_file in enumerate(test_files, start=1):
        print(f"[coverage {idx}/{total_tests}] Running {test_file}...", flush=True)
        coverage_json = repo_path / f".coverage.{Path(test_file).stem}.json"
        junit = repo_path / f"junit.{Path(test_file).stem}.xml"

        cmd = [
            str(python), "-m", "pytest",
            test_file,
            f"--junitxml={junit}",
            "--cov=.",
            f"--cov-report=json:{coverage_json}",
            "-q",
        ]

        try:
            start = time.perf_counter()
            subprocess.run(
                cmd,
                cwd=repo_path,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
            duration = time.perf_counter() - start

            test_durations[test_file] = duration

            if coverage_json.exists():
                try:
                    cov_data = json.loads(coverage_json.read_text(encoding="utf-8"))
                    files_data = cov_data.get("files", {})
                    for file_path, file_data in files_data.items():
                        executed_lines = file_data.get("executed_lines", [])
                        # Convert to relative path
                        rel_path = Path(file_path).relative_to(repo_path).as_posix() if Path(file_path).is_absolute() else file_path
                        covered_lines_by_test.setdefault(test_file, {})[rel_path] = set(executed_lines)
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            test_durations[test_file] = timeout_seconds
        finally:
            # Clean up temp files
            for f in [coverage_json, junit]:
                if f.exists():
                    f.unlink(missing_ok=True)

    return covered_lines_by_test, test_durations


def collect_coverage(
    repo_path: Path,
    revision: str = "HEAD",
    test_command: str = "-m pytest",
    timeout_seconds: int = 900,
    per_test: bool = True,
    install_command: str | None = None,
    context_granularity: str = "file",
) -> dict[str, Any]:
    """Collect coverage mappings for a specific commit.

    Args:
        repo_path: Path to the repository
        revision: Commit to analyse (default HEAD)
        test_command: pytest command to run
        timeout_seconds: Timeout for test execution
        per_test: Legacy compatibility flag. Both values now use observed pytest
                  execution contexts in a single run, aggregated by test file.

    Returns:
        Dict with coverage mappings, durations, and metadata.
    """
    sha = resolve_commit(repo_path, revision)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Coverage timeout must be finite and positive")
    repository_git_dir = run_command(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo_path).strip()
    # Run exactly the requested revision, never the caller's dirty working tree.
    original_repo = repo_path

    # Create temporary venv
    with tempfile.TemporaryDirectory(prefix="changeguard-coverage-") as tmp:
        worktree = Path(tmp) / "repository"
        run_command(["git", "worktree", "add", "--detach", str(worktree), sha], cwd=original_repo)
        try:
            result = _collect_checked_out_coverage(worktree, sha, test_command, timeout_seconds, per_test, Path(tmp), install_command, context_granularity)
            result["repository_git_dir"] = repository_git_dir
            return result
        finally:
            run_command(["git", "worktree", "remove", "--force", str(worktree)], cwd=original_repo)


def _collect_checked_out_coverage(repo_path, sha, test_command, timeout_seconds, per_test, temporary_root, install_command=None, context_granularity="file"):
    if shlex.split(test_command)[:2] != ["-m", "pytest"]:
        raise ValueError("Coverage collection expects a '-m pytest' command.")
    sources, tests = discover(repo_path)
    if not tests:
        raise ValueError("No pytest test files discovered; no coverage collected.")
    venv_path = temporary_root / "venv"

    def setup(args, name):
        result = execute_process(args, repo_path, timeout_seconds, temporary_root / f"{name}.log")
        if result["timed_out"] or result["exit_code"]:
            raise ChangeGuardError(f"Coverage {name} failed or timed out: {result['log_tail']}")

    setup([sys.executable, "-m", "venv", str(venv_path)], "venv")
    python = _python_in_venv(venv_path)
    setup([str(python), "-m", "pip", "install", "-q", "pytest", "pytest-cov", "coverage"], "coverage-dependencies")
    if install_command:
        command = shlex.split(install_command)
        if command == ["-m", "pip", "install", "-e", ".", "pytest"] and not any((repo_path / name).exists() for name in ("pyproject.toml", "setup.py")):
            command = ["-m", "pip", "install", "pytest"]
        setup([str(python), *command], "target-dependencies")
    if (repo_path / "pyproject.toml").exists() or (repo_path / "setup.py").exists():
        # A package installation failure is a collection failure, not evidence
        # that tests did not cover the changed code.
        setup([str(python), "-m", "pip", "install", "-e", ".", "--no-deps", "--quiet"], "source-installation")
    # Contexts preserve attribution in a single run and respect custom pytest
    # arguments, avoiding one full Python startup per test file.
    covered_lines, durations, _ = _run_with_coverage(
        repo_path, venv_path, test_command, timeout_seconds, context_granularity
    )

    # Filter to only source files that are in the repository
    filtered_covered: dict[str, dict[str, set[int]]] = {}
    for test_file, coverage_map in covered_lines.items():
        filtered = {}
        for src_file, lines in coverage_map.items():
            if src_file in sources:
                filtered[src_file] = lines
        if filtered:
            filtered_covered[test_file] = filtered

    return {
        "commit_sha": sha,
        "coverage_mappings": {
            test_file: {src: sorted(lines) for src, lines in cov_map.items()}
            for test_file, cov_map in filtered_covered.items()
        },
        "durations": durations,
        "collected_at": time.time(),
        "per_test_collection": True,
        "collection_mode": "pytest_contexts",
        "context_granularity": context_granularity,
        "legacy_per_test_flag": per_test,
        "attribution": "pytest execution contexts; maps aggregated by test file",
    }


def load_coverage_mapping(path: Path) -> dict[str, Any]:
    """Load a previously saved coverage mapping JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_coverage_mapping(mapping: dict[str, Any], path: Path) -> None:
    """Save coverage mapping to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8")


def compute_coverage_for_changed_code(
    coverage_mapping: dict[str, Any],
    changed_files: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Compute coverage_for_changed_code feature for each test file.

    For each test file, calculate the fraction of changed lines in source files
    that were covered by that test in the historical run.

    Args:
        coverage_mapping: Output from collect_coverage or load_coverage_mapping
        changed_files: Dict of changed file info from git_analyser.changed_file_records
                       (includes path and optionally line ranges if available)

    Returns:
        Dict mapping test_file -> coverage fraction (0.0 to 1.0)
    """
    coverages = coverage_mapping.get("coverage_mappings", {})
    results: dict[str, float] = {}

    # Build set of changed lines per source file
    # Note: changed_file_records doesn't include line numbers by default
    # We would need git diff for that. For now, we use file-level coverage.
    changed_sources = {record["path"] for record in changed_files if record["path"].endswith(".py")}

    for test_file, cov_map in coverages.items():
        covered_lines = 0
        total_changed_lines = 0
        for src_file in changed_sources:
            if src_file in cov_map:
                # For now, count file as covered if any line in that file was executed
                # A more precise version would check specific changed line numbers
                covered_lines += 1
            total_changed_lines += 1
        if total_changed_lines > 0:
            results[test_file] = covered_lines / total_changed_lines
        else:
            results[test_file] = 0.0

    return results
