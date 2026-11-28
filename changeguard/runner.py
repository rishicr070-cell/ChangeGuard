"""Explicit pytest execution with adaptive scheduling and process-tree deadlines."""
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager, suppress
from pathlib import Path

from .git_analyser import resolve_commit
from .git_snapshot import python_snapshot
from .utils import ChangeGuardError, run_command


def duration_range(samples, default):
    values = sorted(float(v) for v in samples if math.isfinite(float(v)) and float(v) > 0)
    if not values:
        return {"median": default, "p95": default, "sample_count": 0, "source": "explicit_estimate"}
    def quantile(q):
        position = (len(values)-1)*q
        low = int(position)
        return values[low] + (values[min(low+1, len(values)-1)]-values[low])*(position-low)
    return {"median": quantile(.5), "p95": quantile(.95), "sample_count": len(values), "source": "prior_observed_runs"}


def stop_process_tree(proc):
    """Terminate only the process tree started by this runner."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=10, check=False)
    else:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def execute_process(args, cwd, timeout, log_path, env=None):
    """No pipe-reading deadlock: logs go to disk while wall-clock is enforced."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Process timeout must be finite and positive")
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_process_tree(proc)
        except BaseException:
            stop_process_tree(proc)
            raise
    with log_path.open("rb") as saved_log:
        saved_log.seek(max(0, saved_log.seek(0, 2)-8192))
        tail = saved_log.read().decode("utf-8", errors="replace")[-4000:]
    return {"exit_code": proc.returncode, "timed_out": timed_out,
            "wall_time_seconds": time.monotonic()-start,
            "log_tail": tail}


def junit_outcomes(path):
    if not path.exists():
        return {}
    outcomes = {}
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return {}
    for case in root.iter("testcase"):
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        state = "skipped" if case.find("skipped") is not None else "error" if case.find("error") is not None else "failed" if case.find("failure") is not None else "passed"
        outcomes[key] = {"outcome": state, "duration_seconds": float(case.get("time", "0"))}
    return outcomes


@contextmanager
def execution_workspace(repo, revision, install_command="-m pip install -e . pytest", setup_timeout=300, python_executable=None):
    """Fresh checkout; explicit interpreter override is useful for local demos."""
    sha = resolve_commit(repo, revision)
    with tempfile.TemporaryDirectory(prefix="changeguard-execute-") as directory:
        root = Path(directory)
        checkout = root / "repository"
        run_command(["git", "worktree", "add", "--detach", str(checkout), sha], cwd=repo)
        setup_started = time.monotonic()
        try:
            # Resolving a POSIX venv symlink escapes the venv and loses its packages.
            python = Path(python_executable).absolute() if python_executable else None
            if python is None:
                venv = root / "venv"
                creation = execute_process([sys.executable, "-m", "venv", str(venv)], checkout, setup_timeout, root / "venv.log")
                if creation["exit_code"] or creation["timed_out"]:
                    raise ChangeGuardError(f"Virtual environment setup failed: {creation['log_tail']}")
                python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                command = shlex.split(install_command)
                if command == ["-m", "pip", "install", "-e", ".", "pytest"] and not any((checkout / name).exists() for name in ("pyproject.toml", "setup.py")):
                    command = ["-m", "pip", "install", "pytest"]
                installation = execute_process([str(python), *command], checkout, setup_timeout, root / "install.log")
                if installation["exit_code"] or installation["timed_out"]:
                    raise ChangeGuardError(f"Dependency installation failed: {installation['log_tail']}")
            yield checkout, python, root, {"commit_sha": sha, "setup_wall_time_seconds": time.monotonic()-setup_started,
                "interpreter": str(python), "isolated_environment": python_executable is None}
        finally:
            run_command(["git", "worktree", "remove", "--force", str(checkout)], cwd=repo)


def validate_plan(repo, revision, recommendation):
    sha = resolve_commit(repo, revision)
    requested = recommendation.get("commit_sha") or recommendation.get("commit")
    if not isinstance(requested, str) or not re.fullmatch(r"[0-9a-fA-F]{40,64}", requested) or resolve_commit(repo, requested) != sha:
        raise ValueError("Recommendation commit does not match the execution revision")
    _, known, _ = python_snapshot(repo, sha)
    plan = []
    seen = set()
    for record in recommendation.get("selected_tests", []):
        name = record["test_file"]
        if name not in known or name in seen:
            raise ValueError(f"Unknown or duplicate test file in execution plan: {name}")
        seen.add(name)
        cost = float(record["estimated_duration"])
        score = float(record["risk_score"])
        if not math.isfinite(cost) or cost <= 0 or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Plan requires positive finite costs and scores in [0,1]")
        plan.append(dict(record))
    return plan


def run_plan(checkout, python, root, plan, budget_seconds, test_command="-m pytest", duration_samples=None, adaptive=True, preserve_order=False):
    """Adapt the remaining selected plan; never add unapproved tests to it."""
    budget = float(budget_seconds)
    if not math.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative")
    command = shlex.split(test_command)
    if command[:2] != ["-m", "pytest"]:
        raise ValueError("Test command must start with '-m pytest'")
    samples = duration_samples or {}
    ranges = {r["test_file"]: duration_range(samples.get(r["test_file"], []), r["estimated_duration"]) for r in plan}
    pending = list(plan)
    executions, outcomes = [], {}
    timeline = []
    scale = 1.0
    start = time.monotonic()
    deadline = start + budget
    reason = "plan_completed"
    while pending:
        remaining = deadline-time.monotonic()
        if remaining <= .05:
            reason = "deadline_reached"
            break
        def conservative(record, current_scale=scale):
            return ranges[record["test_file"]]["p95"]*1.2*current_scale
        eligible = [r for r in pending if conservative(r) <= remaining-.05]
        if not eligible:
            reason = "remaining_tests_do_not_fit_conservative_estimates"
            break
        if adaptive and not preserve_order:
            eligible.sort(key=lambda r: (-int(r.get("is_direct_candidate", False)), -r["risk_score"]/conservative(r), r["test_file"]))
        record = eligible[0]
        pending.remove(record)
        junit = root / f"selected-{len(executions)}.xml"
        allocation = deadline-time.monotonic()-.05
        if allocation <= 0:
            pending.insert(0, record)
            reason = "deadline_reached"
            break
        launch_elapsed = time.monotonic()-start
        process = execute_process([str(python), *command, f"--rootdir={checkout}",
            f"--junitxml={junit}", "-o", "junit_family=xunit2", "--", record["test_file"]],
            checkout, allocation, root / f"selected-{len(executions)}.log")
        observed = junit_outcomes(junit)
        valid = process["exit_code"] in (0, 1) and not process["timed_out"] and bool(observed) and not any(r["outcome"] == "error" for r in observed.values())
        executions.append({"test_file": record["test_file"], **process,
            "started_at_elapsed_seconds": launch_elapsed,
            "finished_at_elapsed_seconds": time.monotonic()-start,
            "estimated_range": ranges[record["test_file"]], "scaled_p95_seconds": conservative(record),
            "valid_completed_run": valid, "outcomes": observed if valid else {}})
        if valid:
            outcomes.update(observed)
            if adaptive:
                scale = max(scale, process["wall_time_seconds"]/max(.001, ranges[record["test_file"]]["p95"]))
            timeline.append({"elapsed_seconds": time.monotonic()-start,
                "completed_test_cases": len(outcomes),
                "detected_assertion_failures": sum(record["outcome"] == "failed" for record in outcomes.values())})
        elif process["timed_out"]:
            reason = "deadline_terminated_active_test"
            break
        else:
            reason = "pytest_infrastructure_or_collection_error"
            break
    elapsed = time.monotonic()-start
    return {"budget_seconds": budget, "wall_time_seconds": elapsed, "stop_reason": reason,
        "deadline_exceeded_seconds": max(0., elapsed-budget), "executions": executions,
        "outcomes": outcomes, "unstarted_tests": [r["test_file"] for r in pending],
        "adaptive": adaptive, "duration_scale_final": scale,
        "failure_detection_timeline": timeline,
        "deadline_note": "Deadline stops process trees; OS scheduling and termination latency are measured, not assumed zero."}


def full_suite(checkout, python, root, timeout_seconds, test_command="-m pytest"):
    command = shlex.split(test_command)
    if command[:2] != ["-m", "pytest"]:
        raise ValueError("Test command must start with '-m pytest'")
    junit = root / "full.xml"
    process = execute_process([str(python), *command, f"--rootdir={checkout}",
        f"--junitxml={junit}", "-o", "junit_family=xunit2"], checkout, timeout_seconds, root / "full.log")
    outcomes = junit_outcomes(junit)
    return {**process, "outcomes": outcomes,
        "valid_completed_run": process["exit_code"] in (0, 1) and not process["timed_out"] and bool(outcomes)}

