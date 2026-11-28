"""Collect historical pytest outcomes in isolated Git worktrees.

This module is deliberately opt-in. It executes a repository's own installation
and test commands only when invoked with the CLI's ``collect-outcomes`` command.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .git_analyser import history
from .runner import execute_process
from .utils import ChangeGuardError, run_command


def parse_junit_xml(path: Path) -> dict[str, dict[str, Any]]:
    """Read pytest JUnit XML into ChangeGuard's stable outcome format."""
    if not path.exists():
        return {}
    root = ET.parse(path).getroot()
    outcomes: dict[str, dict[str, Any]] = {}
    for case in root.iter("testcase"):
        classname = case.attrib.get("classname", "")
        name = case.attrib.get("name", "")
        test_id = f"{classname}::{name}" if classname else name
        state = "skipped" if case.find("skipped") is not None else "error" if case.find("error") is not None else "failed" if case.find("failure") is not None else "passed"
        outcomes[test_id] = {
            "outcome": state,
            "duration_seconds": round(float(case.attrib.get("time", "0")), 6),
        }
    return outcomes


def exclude_persistent_failures(results: dict[str, dict[str, dict[str, Any]]], minimum_commits: int = 3) -> list[str]:
    """Remove tests failing in every observed commit from training labels.

    A test that fails in every environment is normally a setup incompatibility,
    not evidence that a particular code change introduced a regression.
    """
    observed: dict[str, list[str]] = {}
    for commit_outcomes in results.values():
        for test_name, record in commit_outcomes.items():
            observed.setdefault(test_name, []).append(str(record.get("outcome")))
    excluded = sorted(name for name, states in observed.items() if len(states) >= minimum_commits and all(state == "failed" for state in states))
    for commit_outcomes in results.values():
        for name in excluded:
            commit_outcomes.pop(name, None)
    return excluded


def select_commits(repo_path: Path, history_limit: int, revision: str = "HEAD") -> list[str]:
    """Choose oldest-to-newest commits from the recent history window."""
    return [str(entry["sha"]) for entry in reversed(history(repo_path, history_limit, revision))]


def _python_in_venv(venv_path: Path) -> Path:
    return venv_path / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _run(args: list[str], cwd: Path, timeout_seconds: int) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix="changeguard-outcome-process-") as directory:
        result = execute_process(args, cwd, timeout_seconds, Path(directory) / "process.log")
    if result["timed_out"]:
        raise ChangeGuardError(f"Outcome command exceeded {timeout_seconds}s; process tree stopped. {result['log_tail']}")
    return subprocess.CompletedProcess(args, result["exit_code"], result["log_tail"], "")


def collect_outcomes(
    repo_path: Path,
    history_limit: int,
    output_path: Path,
    install_command: str = "-m pip install -e . pytest",
    test_command: str = "-m pytest",
    timeout_seconds: int = 900,
    revision: str = "HEAD",
) -> dict[str, Any]:
    """Run historical pytest suites and save only the observed results.

    Each commit is checked out in a disposable Git worktree with its own virtual
    environment. Failed setup or test collection is recorded as a collection
    failure and never fabricated as individual test failures.
    """
    commits = select_commits(repo_path, history_limit, revision)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Persist each completed revision so a long corpus job survives interruption.
    results: dict[str, dict[str, Any]] = (
        json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
    )
    summary: dict[str, Any] = {"repository": str(repo_path), "commit_count": len(commits), "completed_commits": [], "collection_failures": [], "install_command": install_command, "test_command": test_command, "python": sys.version, "revision": revision}
    temp_root = Path(tempfile.mkdtemp(prefix="changeguard-outcomes-"))
    try:
        for index, sha in enumerate(commits, start=1):
            if sha in results:
                summary["completed_commits"].append({"sha": sha, "test_count": len(results[sha]), "resumed": True})
                continue
            print(f"[outcomes {index}/{len(commits)}] Checking out {sha[:8]}...", flush=True)
            worktree = temp_root / f"commit-{index}"
            try:
                run_command(["git", "worktree", "add", "--detach", str(worktree), sha], cwd=repo_path)
                venv = worktree / ".changeguard-venv"
                print(f"[outcomes {index}/{len(commits)}] Creating venv & installing dependencies...", flush=True)
                create = _run([sys.executable, "-m", "venv", str(venv)], worktree, timeout_seconds)
                if create.returncode != 0:
                    raise ChangeGuardError((create.stderr or create.stdout)[-2000:] or "virtual environment creation failed")
                python = _python_in_venv(venv)
                install = _run([str(python), *shlex.split(install_command)], worktree, timeout_seconds)
                if install.returncode != 0:
                    raise ChangeGuardError((install.stderr or install.stdout)[-2000:] or "dependency installation failed")
                junit = worktree / "changeguard-junit.xml"
                test_args = [str(python), *shlex.split(test_command), f"--junitxml={junit}"]
                print(f"[outcomes {index}/{len(commits)}] Running pytest...", flush=True)
                started = time.perf_counter()
                tests = _run(test_args, worktree, timeout_seconds)
                wall_time = round(time.perf_counter() - started, 3)
                if tests.returncode not in (0, 1):
                    raise ChangeGuardError((tests.stderr or tests.stdout)[-2000:] or f"pytest infrastructure exit {tests.returncode}")
                collected = parse_junit_xml(junit)
                if not collected:
                    raise ChangeGuardError((tests.stderr or tests.stdout)[-2000:] or "pytest produced no JUnit test cases")
                if any(record["outcome"] == "error" for record in collected.values()):
                    raise ChangeGuardError("pytest reported setup/teardown errors; this run cannot supply training labels")
                results[sha] = collected
                output_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
                summary["completed_commits"].append({"sha": sha, "test_count": len(collected), "pytest_exit_code": tests.returncode, "wall_time_seconds": wall_time})
                print(f"[outcomes {index}/{len(commits)}] Completed {len(collected)} tests in {wall_time}s.", flush=True)
            except (ChangeGuardError, subprocess.TimeoutExpired) as exc:
                print(f"[outcomes {index}/{len(commits)}] Failed: {str(exc).splitlines()[0]}", flush=True)
                summary["collection_failures"].append({"sha": sha, "reason": str(exc)})
            finally:
                if worktree.exists():
                    run_command(["git", "worktree", "remove", "--force", str(worktree)], cwd=repo_path)
        excluded = exclude_persistent_failures(results)
        summary["excluded_persistent_failures"] = excluded
        output_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
        summary_path = output_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        summary["outcomes_path"] = str(output_path)
        summary["summary_path"] = str(summary_path)
        return summary
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
