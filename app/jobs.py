"""Single-queue local workspace jobs with persisted results and cancellation."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from changeguard.config import PROJECT_ROOT, REPORTS_DIR
from changeguard.git_analyser import first_parent
from changeguard.runner import stop_process_tree


def now():
    return datetime.now(timezone.utc).isoformat()


class JobQueue:
    def __init__(self, directory=None):
        self.directory = Path(
            directory or os.environ.get("CHANGEGUARD_WORKSPACE_DIR") or REPORTS_DIR / "workspace"
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.processes = {}
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="changeguard-workspace"
        )
        for path in self.directory.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(job, dict) or job.get("id") != path.parent.name:
                    continue
                if job.get("status") not in {
                    "queued", "running", "cancelling", "completed", "partial",
                    "failed", "cancelled", "interrupted",
                }:
                    continue
                if not isinstance(job.get("config", {}), dict) or not isinstance(job.get("result", {}), dict):
                    continue
                for key, value in {
                    "created_at": now(), "action": "unknown", "config": {}, "result": {},
                    "stage": "Restored job", "error": None,
                }.items():
                    job.setdefault(key, value)
                if not isinstance(job["created_at"], str):
                    continue
                if job["status"] in {"queued", "running", "cancelling"}:
                    job.update(
                        status="interrupted", error="Server restarted before this job finished."
                    )
                self.jobs[job["id"]] = job
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def save(self, job):
        directory = self.directory / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / "job.tmp"
        temp.write_text(json.dumps(job, indent=2), encoding="utf-8")
        temp.replace(directory / "job.json")

    def snapshot(self, ident):
        with self.lock:
            if ident not in self.jobs:
                raise KeyError(ident)
            job = json.loads(json.dumps(self.jobs[ident]))
        log = self.directory / ident / "run.log"
        try:
            with log.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, 2) - 96000))
                job["log"] = stream.read().decode("utf-8", errors="replace")[-24000:]
        except FileNotFoundError:
            job["log"] = ""
        return job

    def submit(self, config):
        ident = uuid.uuid4().hex
        job = {
            "id": ident,
            "action": config["action"],
            "status": "queued",
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
            "stage": "Waiting for a worker",
            "config": config,
            "result": {},
            "error": None,
            "cancel_requested": False,
        }
        with self.lock:
            self.jobs[ident] = job
            self.save(job)
        self.executor.submit(self.work, ident)
        return ident

    def cancel(self, ident):
        with self.lock:
            job = self.jobs[ident]
            if job["status"] not in {"running", "queued", "cancelling"}:
                return
            job["cancel_requested"] = True
            job["status"] = "cancelling"
            self.save(job)
            proc = self.processes.get(ident)
        if proc is not None:
            stop_process_tree(proc)

    def command(self, job, args, stage, timeout=1800, allowed=(0,)):
        with self.lock:
            if job["cancel_requested"]:
                raise InterruptedError("Cancelled by user")
            job["stage"] = stage
            self.save(job)
        directory = self.directory / job["id"]
        started = time.monotonic()
        with (directory / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"\n--- {stage} ---\n")
            log.flush()
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "changeguard.cli", *args],
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                start_new_session=os.name != "nt",
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            with self.lock:
                self.processes[job["id"]] = proc
            try:
                while proc.poll() is None:
                    if job["cancel_requested"]:
                        stop_process_tree(proc)
                        raise InterruptedError("Cancelled by user")
                    if time.monotonic() - started > timeout:
                        stop_process_tree(proc)
                        raise TimeoutError(f"{stage} exceeded its {timeout:g}s job timeout")
                    time.sleep(0.15)
                if job["cancel_requested"]:
                    raise InterruptedError("Cancelled by user")
                if proc.returncode not in allowed:
                    raise RuntimeError(
                        f"{stage} exited with code {proc.returncode}. Open the run log for details."
                    )
            finally:
                with self.lock:
                    self.processes.pop(job["id"], None)

    def work(self, ident):
        job = self.jobs[ident]
        config = job["config"]
        directory = self.directory / ident

        def load(name):
            return json.loads((directory / name).read_text(encoding="utf-8"))

        try:
            with self.lock:
                if job["cancel_requested"]:
                    raise InterruptedError("Cancelled by user")
                job.update(status="running", started_at=now(), stage="Opening repository")
                self.save(job)
            action = config["action"]
            if action in {"analyse", "recommend", "collect"}:
                # Resolve exactly once. Subsequent stages cannot drift with HEAD.
                self.command(
                    job,
                    [
                        "analyse",
                        "--repo",
                        config["repo"],
                        "--commit",
                        config["commit"],
                        "--history-limit",
                        "10",
                        "--output",
                        str(directory / "analysis.json"),
                    ],
                    "Reading repository and commit",
                    600,
                )
                analysis = load("analysis.json")
                repo = analysis["repository"]["path"]
                sha = analysis["commit"]["sha"]
                job["context"] = {
                    "repo": repo,
                    "commit_sha": sha,
                    "requested_repo": config["repo"],
                    "requested_commit": config["commit"],
                }
                job["result"]["analysis"] = analysis
                if action == "analyse":
                    self.command(
                        job,
                        [
                            "change-report",
                            "--repo",
                            repo,
                            "--commit",
                            sha,
                            "--output",
                            str(directory / "change.json"),
                        ],
                        "Tracing changed code and test dependencies",
                        600,
                    )
                    job["result"]["change"] = load("change.json")
                elif action == "recommend":
                    args = [
                        "recommend",
                        "--repo",
                        repo,
                        "--commit",
                        sha,
                        "--budget-seconds",
                        str(config["budget_seconds"]),
                        "--strategy",
                        config["strategy"],
                        "--top-k",
                        str(config["top_k"]),
                        "--min-risk",
                        str(config["min_risk"]),
                        "--unknown-duration-seconds",
                        str(config["unknown_duration_seconds"]),
                        "--model-dir",
                        config["model_dir"],
                        "--output",
                        str(directory / "plan.json"),
                    ]
                    for field, flag in (
                        ("outcomes_path", "--outcomes"),
                        ("coverage_path", "--coverage"),
                        ("dataset_path", "--dataset"),
                        ("model_name", "--model-name"),
                    ):
                        if config.get(field):
                            args.extend([flag, config[field]])
                    if config["allow_cold_start"]:
                        args.append("--allow-cold-start")
                    self.command(job, args, "Scoring and selecting relevant tests", 900)
                    job["result"]["recommendation"] = load("plan.json")
                else:
                    evidence = {}
                    errors = []
                    stages = [
                        (
                            "outcomes",
                            [
                                "collect-outcomes",
                                "--repo",
                                repo,
                                "--commit",
                                sha,
                                "--history-limit",
                                str(config["history_limit"]),
                                "--install-command",
                                config["install_command"],
                                "--test-command",
                                config["test_command"],
                                "--timeout",
                                str(config["setup_timeout"]),
                            ],
                        )
                    ]
                    parent = first_parent(Path(repo), sha)
                    if parent:
                        stages.append(
                            (
                                "coverage",
                                [
                                    "collect-coverage",
                                    "--repo",
                                    repo,
                                    "--commit",
                                    parent,
                                    "--install-command",
                                    config["install_command"],
                                    "--test-command",
                                    config["test_command"],
                                    "--timeout",
                                    str(config["setup_timeout"]),
                                ],
                            )
                        )
                    else:
                        errors.append("This root commit has no parent coverage.")
                    for name, args in stages:
                        output = directory / f"{name}.json"
                        try:
                            self.command(
                                job,
                                [*args, "--output", str(output)],
                                f"Collecting prior {name}",
                                3600,
                            )
                            observed = json.loads(output.read_text(encoding="utf-8"))
                            if name == "outcomes":
                                summary_path = output.with_suffix(".summary.json")
                                if summary_path.exists():
                                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                                    failures = summary.get("collection_failures", [])
                                    if failures:
                                        errors.append(
                                            f"Outcome collection failed for {len(failures)} commit(s). Inspect the collection summary and log."
                                        )
                                usable = any(bool(tests) for tests in observed.values())
                            else:
                                usable = bool(observed.get("coverage_mappings"))
                            if usable:
                                evidence[f"{name}_path"] = str(output)
                            else:
                                errors.append(f"No usable {name} observations were collected.")
                        except (RuntimeError, TimeoutError) as exc:
                            errors.append(str(exc))
                    job["result"].update(evidence=evidence, collection_warnings=errors)
                    if errors:
                        job["status"] = "partial"
            elif action == "execute":
                reference = self.snapshot(config["plan_job_id"])
                if (
                    reference["status"] != "completed"
                    or "recommendation" not in reference["result"]
                ):
                    raise ValueError("Choose a completed test plan before execution")
                context = reference["context"]
                if config["repo"] and config["repo"] not in {
                    context["repo"],
                    context["requested_repo"],
                }:
                    raise ValueError(
                        "The repository changed. Build a new test plan before execution."
                    )
                job["context"] = context
                args = [
                    "run-selected",
                    "--repo",
                    context["repo"],
                    "--commit",
                    context["commit_sha"],
                    "--recommendation",
                    str(self.directory / reference["id"] / "plan.json"),
                    "--output",
                    str(directory / "execution.json"),
                    "--setup-timeout",
                    str(config["setup_timeout"]),
                    "--full-timeout",
                    str(config["full_timeout"]),
                    "--install-command",
                    config["install_command"],
                    "--test-command",
                    config["test_command"],
                ]
                if config["compare_full"]:
                    args.append("--compare-full")
                if config["python_mode"] == "current":
                    args.extend(["--python", sys.executable])
                if config.get("outcomes_path"):
                    args.extend(["--outcomes", config["outcomes_path"]])
                self.command(
                    job,
                    args,
                    "Preparing environment and running approved test plan",
                    7200,
                    allowed=(0, 1, 2),
                )
                if not (directory / "execution.json").exists():
                    raise RuntimeError(
                        "Execution stopped before producing a report; inspect the log"
                    )
                job["result"]["execution"] = load("execution.json")
                execution = job["result"]["execution"]
                if (
                    execution["selected_run"]["stop_reason"] != "plan_completed"
                    or execution.get("comparison", {}).get("comparison_valid") is False
                ):
                    job["status"] = "partial"
            elif action in {"train", "evaluate"}:
                args = [
                    "train-calibrated" if action == "train" else "evaluate-calibrated",
                    "--dataset",
                    config["dataset_path"],
                    "--method",
                    config["calibration_method"],
                    "--report-dir",
                    str(directory),
                ]
                if action == "train":
                    from changeguard.deployment import candidate_model_directory
                    candidate = candidate_model_directory()
                    args.extend(["--model-dir", str(candidate)])
                    job["result"]["candidate_model_dir"] = str(candidate)
                self.command(job, args, "Training and evaluating calibrated models", 7200)
                source = directory / (
                    "calibrated-evaluation.json"
                    if action == "train"
                    else "cross-project-calibrated.json"
                )
                shutil.copyfile(source, directory / "evaluation.json")
                job["result"]["evaluation"] = load("evaluation.json")
            with self.lock:
                if job["cancel_requested"]:
                    raise InterruptedError("Cancelled by user")
                if job["status"] != "partial":
                    job["status"] = "completed"
                job["stage"] = (
                    "Finished" if job["status"] == "completed" else "Finished with issues"
                )
        except InterruptedError:
            job.update(status="cancelled", stage="Cancelled", error="Cancelled by user")
        except Exception as exc:
            job.update(status="failed", stage="Stopped", error=str(exc))
        finally:
            with self.lock:
                job["finished_at"] = now()
                self.save(job)
