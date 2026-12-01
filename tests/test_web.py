"""Integration tests for the replacement web workspace, not the removed UI."""

import json
import time

import pytest
from fastapi.testclient import TestClient
from test_pipeline import command, make_repository

from app import web
from app.jobs import JobQueue


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    queue = JobQueue(tmp_path / "jobs")
    monkeypatch.setattr(web, "queue", queue)
    monkeypatch.setattr(web, "active_scope", lambda: {})
    with TestClient(web.app) as client:
        yield client, queue
    queue.executor.shutdown(wait=True, cancel_futures=True)


def wait(client, ident):
    until = time.monotonic() + 60
    while time.monotonic() < until:
        job = client.get(f"/api/jobs/{ident}").json()
        if job["status"] not in {"queued", "running", "cancelling"}:
            return job
        time.sleep(0.1)
    raise AssertionError("Workspace job did not finish")


def test_workspace_serves_new_frontend_and_catalog(workspace):
    client, _ = workspace
    page = client.get("/")
    assert page.status_code == 200 and "workspace.js" in page.text
    assert "streamlit" not in page.text.lower()
    assert client.get("/assets/workspace.css").status_code == 200
    assert client.get("/assets/workspace.js").status_code == 200
    assert client.get("/health").json()["status"] == "ready"
    catalog = client.get("/api/workspace").json()
    assert isinstance(catalog["models"], list)
    assert isinstance(catalog["datasets"], list)


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "recommend", "repo": ""},
        {"action": "recommend", "repo": "x", "budget_seconds": 0},
        {"action": "recommend", "repo": "x", "strategy": "invented"},
        {"action": "execute", "plan_job_id": "missing"},
        {"action": "train", "dataset_path": "missing.csv"},
    ],
)
def test_invalid_workspace_requests_never_start_jobs(workspace, payload):
    client, queue = workspace
    assert client.post("/api/jobs", json=payload).status_code == 422
    assert not queue.jobs


def test_real_frontend_api_workflow_pins_commit_and_measures_execution(workspace, tmp_path):
    client, queue = workspace
    repo = make_repository(tmp_path)
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "change math implementation"], repo)
    payload = {
        "action": "recommend",
        "repo": str(repo),
        "budget_seconds": 30,
        "strategy": "dependency_only",
    }
    response = client.post("/api/jobs", json=payload)
    assert response.status_code == 202
    plan = wait(client, response.json()["id"])
    assert plan["status"] == "completed", plan.get("log")
    assert len(plan["context"]["commit_sha"]) == 40
    assert (
        plan["result"]["recommendation"]["selected_tests"][0]["test_file"] == "tests/test_maths.py"
    )
    assert client.get(f"/api/jobs/{plan['id']}/files/plan.json").status_code == 200
    # Move HEAD after planning. Execution must still run the immutable approved commit.
    (repo / "tests/test_maths.py").write_text(
        "def test_changed_after_plan():\n    assert False\n", encoding="utf-8"
    )
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "move HEAD after approved plan"], repo)
    response = client.post(
        "/api/jobs",
        json={
            "action": "execute",
            "repo": str(repo),
            "plan_job_id": plan["id"],
            "python_mode": "current",
            "compare_full": True,
        },
    )
    execution = wait(client, response.json()["id"])
    assert execution["status"] == "completed", execution.get("log")
    report = execution["result"]["execution"]
    assert report["commit_sha"] == plan["context"]["commit_sha"]
    assert report["selected_run"]["stop_reason"] == "plan_completed"
    assert report["selected_run"]["wall_time_seconds"] > 0
    assert all(r["outcome"] == "passed" for r in report["selected_run"]["outcomes"].values())
    assert report["comparison"]["comparison_valid"]
    assert client.get(f"/api/jobs/{execution['id']}/files/execution.html").status_code == 200
    assert len(client.get("/api/jobs").json()) == 2
    restored = JobQueue(queue.directory)
    assert restored.snapshot(execution["id"])["result"] == execution["result"]
    restored.executor.shutdown()


def test_job_failure_and_missing_artifacts_are_visible(workspace):
    client, _ = workspace
    response = client.post(
        "/api/jobs", json={"action": "analyse", "repo": "Z:/missing-changeguard-test-repo"}
    )
    job = wait(client, response.json()["id"])
    assert job["status"] == "failed" and job["error"]
    assert "does not exist" in job["log"]
    assert client.get(f"/api/jobs/{job['id']}/files/plan.json").status_code == 404
    assert client.get("/api/jobs/unknown").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/files/job.json").status_code == 404
    assert client.get("/api/report", params={"path": "../pyproject.toml"}).status_code == 404


def test_cancelled_queued_job_does_not_start(workspace):
    client, queue = workspace
    barrier = __import__("threading").Event()
    blocker = queue.executor.submit(barrier.wait, 10)
    try:
        response = client.post("/api/jobs", json={"action": "analyse", "repo": "unused"})
        ident = response.json()["id"]
        assert client.post(f"/api/jobs/{ident}/cancel").status_code == 200
    finally:
        barrier.set()
        blocker.result(10)
    job = wait(client, ident)
    assert job["status"] == "cancelled"
    assert not job["log"]


def test_restart_marks_unfinished_jobs_interrupted(tmp_path):
    directory = tmp_path / "persisted"
    job_dir = directory / "abc"
    job_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(
        json.dumps({"id": "abc", "status": "running"}), encoding="utf-8"
    )
    queue = JobQueue(directory)
    assert queue.snapshot("abc")["status"] == "interrupted"
    queue.executor.shutdown()


def test_evidence_collection_exposes_empty_and_partial_failure(workspace, tmp_path, monkeypatch):
    client, queue = workspace
    repo = make_repository(tmp_path)

    def fake_command(job, args, stage, timeout=1800, allowed=(0,)):
        output = __import__("pathlib").Path(args[args.index("--output") + 1])
        if args[0] == "analyse":
            from changeguard.cli import analyse

            output.write_text(json.dumps(analyse(str(repo), "HEAD", 1)), encoding="utf-8")
        elif args[0] == "collect-outcomes":
            assert args[args.index("--commit") + 1] == job["context"]["commit_sha"]
            output.write_text("{}", encoding="utf-8")
            output.with_suffix(".summary.json").write_text(
                json.dumps({"collection_failures": [{"reason": "setup failed"}]}), encoding="utf-8"
            )

    monkeypatch.setattr(queue, "command", fake_command)
    response = client.post("/api/jobs", json={"action": "collect", "repo": str(repo)})
    job = wait(client, response.json()["id"])
    assert job["status"] == "partial"
    assert not job["result"]["evidence"]
    assert any("No usable outcomes" in warning for warning in job["result"]["collection_warnings"])
    assert client.get(f"/api/jobs/{job['id']}/files/outcomes.summary.json").status_code == 200


@pytest.mark.parametrize("action,report_name", [
    ("train", "calibrated-evaluation.json"),
    ("evaluate", "cross-project-calibrated.json"),
])
def test_model_jobs_keep_live_models_unchanged_and_retain_their_report(
    workspace, tmp_path, monkeypatch, action, report_name
):
    client, queue = workspace
    dataset = tmp_path / "labelled.csv"
    dataset.write_text("label_available,label_test_failed\n1,1\n", encoding="utf-8")
    model_dir = tmp_path / "selected-models"

    def fake_command(job, args, stage, timeout=1800, allowed=(0,)):
        if action == "train":
            from changeguard.config import MODELS_DIR
            candidate = __import__("pathlib").Path(args[args.index("--model-dir") + 1])
            assert candidate.is_relative_to(MODELS_DIR / "candidates")
            assert candidate != model_dir
        else:
            assert "--model-dir" not in args
        report_dir = __import__("pathlib").Path(args[args.index("--report-dir") + 1])
        assert report_dir == queue.directory / job["id"]
        assert args[0] == ("train-calibrated" if action == "train" else "evaluate-calibrated")
        (report_dir / report_name).write_text(
            json.dumps({"comprehensive_metrics": {"logistic_regression": {"f1": 0.4}}}),
            encoding="utf-8",
        )

    monkeypatch.setattr(queue, "command", fake_command)
    response = client.post(
        "/api/jobs",
        json={"action": action, "dataset_path": str(dataset), "model_dir": str(model_dir)},
    )
    job = wait(client, response.json()["id"])
    assert job["status"] == "completed"
    assert job["result"]["evaluation"]["comprehensive_metrics"]["logistic_regression"]["f1"] == 0.4


def test_collection_window_can_be_pinned_before_head(tmp_path):
    from changeguard.git_analyser import resolve_commit
    from changeguard.outcome_collector import select_commits

    repo = make_repository(tmp_path)
    original = resolve_commit(repo)
    (repo / "README.txt").write_text("new commit", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "new tip"], repo)
    assert select_commits(repo, 5, original) == [original]


@pytest.mark.parametrize("changed", [
    {"commit": "another-revision"}, {"budget_seconds": 60},
    {"strategy": "random"}, {"repo": "another-repository"},
    {"outcomes_path": "changed.json"},
])
def test_execution_rejects_explicitly_changed_plan_inputs_before_queueing(workspace, changed):
    client, queue = workspace
    config = web.JobRequest(action="recommend", repo="example", budget_seconds=30).model_dump()
    queue.jobs["saved"] = {
        "id": "saved", "status": "completed", "action": "recommend", "config": config,
        "result": {"recommendation": {"selected_tests": []}},
        "context": {"repo": "/resolved/example", "requested_repo": "example",
                    "requested_commit": "HEAD", "commit_sha": "a" * 40},
    }
    response = client.post("/api/jobs", json={"action": "execute", "plan_job_id": "saved", **changed})
    assert response.status_code == 422
    assert "new test plan" in response.json()["detail"]
    assert list(queue.jobs) == ["saved"]


def test_corrupt_optional_summary_does_not_take_down_workspace(workspace, tmp_path, monkeypatch):
    client, _ = workspace
    monkeypatch.setattr(web, "DATASETS_DIR", tmp_path)
    (tmp_path / "swe-bench-expanded.summary.json").write_text("[]", encoding="utf-8")
    response = client.get("/api/workspace")
    assert response.status_code == 200
    assert response.json()["dataset_summary"] == {}
    assert response.json()["warnings"]


def test_collection_forwards_install_command_to_parent_coverage(workspace, tmp_path, monkeypatch):
    client, queue = workspace
    repo = make_repository(tmp_path)
    command(["git", "commit", "--allow-empty", "-m", "second revision"], repo)
    collected = []

    def fake_command(job, args, stage, timeout=1800, allowed=(0,)):
        output = __import__("pathlib").Path(args[args.index("--output") + 1])
        if args[0] == "analyse":
            from changeguard.cli import analyse
            output.write_text(json.dumps(analyse(str(repo), "HEAD", 1)), encoding="utf-8")
        else:
            collected.append(args)
            output.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(queue, "command", fake_command)
    response = client.post("/api/jobs", json={"action": "collect", "repo": str(repo), "install_command": "-m pip install custom-extra"})
    job = wait(client, response.json()["id"])
    coverage = next(args for args in collected if args[0] == "collect-coverage")
    assert coverage[coverage.index("--install-command") + 1] == "-m pip install custom-extra"
    assert job["status"] == "partial"


def test_invalid_persisted_json_shapes_do_not_break_job_startup(tmp_path):
    for name, content in {"array": "[]", "mismatch": '{"id":"other","status":"running"}', "old": '{"id":"old","status":"running"}'}.items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / "job.json").write_text(content, encoding="utf-8")
    queue = JobQueue(tmp_path)
    try:
        assert list(queue.jobs) == ["old"]
        restored = queue.snapshot("old")
        assert restored["status"] == "interrupted"
        assert isinstance(restored["created_at"], str)
    finally:
        queue.executor.shutdown()


@pytest.mark.parametrize("stop,comparison", [
    ("remaining_tests_do_not_fit_conservative_estimates", {}),
    ("plan_completed", {"comparison_valid": False}),
])
def test_incomplete_execution_or_invalid_comparison_is_partial(workspace, monkeypatch, stop, comparison):
    client, queue = workspace
    config = web.JobRequest(action="recommend", repo="example", budget_seconds=30).model_dump()
    queue.jobs["saved"] = {
        "id": "saved", "status": "completed", "action": "recommend", "config": config,
        "created_at": "2026-01-01T00:00:00+00:00",
        "result": {"recommendation": {"selected_tests": []}},
        "context": {"repo": "/resolved/example", "requested_repo": "example",
                    "requested_commit": "HEAD", "commit_sha": "a" * 40},
    }

    def command(job, args, *rest, **kwargs):
        output = __import__("pathlib").Path(args[args.index("--output") + 1])
        output.write_text(json.dumps({"selected_run": {"stop_reason": stop}, "comparison": comparison}), encoding="utf-8")

    monkeypatch.setattr(queue, "command", command)
    response = client.post("/api/jobs", json={"action": "execute", "plan_job_id": "saved"})
    assert response.status_code == 202
    assert wait(client, response.json()["id"])["status"] == "partial"
