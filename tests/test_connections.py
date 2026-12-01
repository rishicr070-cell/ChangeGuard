"""Request contracts and real boundaries between HTTP, CLI and Git snapshots."""

import asyncio
import json
import subprocess
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from test_pipeline import command, make_repository

from app import api
from changeguard import cli
from changeguard.feature_builder import build_historical_dataset
from changeguard.git_analyser import resolve_commit


@pytest.mark.parametrize("route,payload,expected", [
    ("analyse", {"repo": "sample", "commit": "old", "history_limit": 7}, {"--commit": "old", "--history-limit": "7"}),
    ("change-report", {"repo": "sample", "commit": "old"}, {"--commit": "old"}),
    ("build-dataset", {"repo": "sample", "outcomes_path": "prior.json", "coverage_path": "cover.json"}, {"--outcomes": "prior.json", "--coverage": "cover.json"}),
    ("collect-outcomes", {"repo": "sample", "commit": "old", "output_path": "out.json", "install_command": "-m pip install custom", "timeout": 17}, {"--commit": "old", "--install-command": "-m pip install custom", "--timeout": "17"}),
    ("collect-coverage", {"repo": "sample", "output_path": "out.json", "install_command": "-m pip install custom", "per_test": False}, {"--install-command": "-m pip install custom"}),
    ("recommend", {"repo": "sample", "budget_seconds": 30, "strategy": "random", "seed": 91, "model_name": "chosen"}, {"--seed": "91", "--model-name": "chosen"}),
    ("train", {"dataset_path": "data.csv"}, {"--dataset": "data.csv"}),
    ("train-cross-project", {"dataset_path": "data.csv"}, {"--dataset": "data.csv"}),
    ("train-calibrated", {"dataset_path": "data.csv", "method": "platt"}, {"--method": "platt"}),
    ("evaluate-calibrated", {"dataset_path": "data.csv", "method": "platt"}, {"--method": "platt"}),
    ("download-swe-bench-lite", {"output_path": "records.jsonl", "limit_per_repository": 9}, {"--limit-per-repository": "9"}),
    ("build-swe-bench-dataset", {"records_path": "records.jsonl", "output_path": "data.csv"}, {"--records": "records.jsonl", "--output": "data.csv"}),
])
def test_every_direct_post_route_forwards_a_valid_cli_contract(monkeypatch, route, payload, expected):
    captured = []

    def run(args):
        captured.extend(args)
        cli.build_parser().parse_args(args)
        return 0, json.dumps({"ok": True}), ""

    monkeypatch.setattr(api, "run_cli_command", run)
    with TestClient(api.app) as client:
        response = client.post(f"/{route}", json=payload)
    assert response.status_code == 200, response.text
    assert captured[0] == route
    for flag, value in expected.items():
        assert captured[captured.index(flag) + 1] == value
    if payload.get("per_test") is False:
        assert "--no-per-test" in captured


def test_direct_cli_failure_preserves_useful_error(monkeypatch):
    monkeypatch.setattr(api, "run_cli_command", lambda args: (2, "Repository does not exist", ""))
    with TestClient(api.app) as client:
        response = client.post("/analyse", json={"repo": "missing"})
    assert response.status_code == 400
    assert "does not exist" in response.json()["detail"]


def test_direct_request_does_not_block_the_asgi_event_loop(monkeypatch):
    started, release = threading.Event(), threading.Event()

    def run(args):
        started.set()
        release.wait(5)
        return 0, "{}", ""

    monkeypatch.setattr(api, "run_cli_command", run)

    async def check():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            pending = asyncio.create_task(client.post("/analyse", json={"repo": "sample"}))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                response = await asyncio.wait_for(client.get("/"), 2)
                assert response.status_code == 200
                assert not pending.done(), "The CLI request blocked all other requests"
            finally:
                release.set()
                await pending

    asyncio.run(check())


def test_direct_timeout_stops_the_process_tree_and_returns_504(monkeypatch):
    class Process:
        calls = 0

        def communicate(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("cli", timeout)
            return "", ""

    process = Process()
    stopped = []
    monkeypatch.setattr(api.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(api, "stop_process_tree", stopped.append)
    with TestClient(api.app) as client:
        response = client.post("/analyse", json={"repo": "sample"})
    assert response.status_code == 504
    assert stopped == [process]


def test_direct_catalog_and_utf8_report_use_configured_storage(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "calibrated").mkdir(parents=True)
    (models / "calibrated/example.joblib").write_bytes(b"inventory only")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "unicode.json").write_text('{"message":"résultat ✓"}', encoding="utf-8")
    (reports / "broken.json").write_text("{broken", encoding="utf-8")
    (reports / "directory.json").mkdir()
    monkeypatch.setattr(api, "MODELS_DIR", models)
    monkeypatch.setattr(api, "REPORTS_DIR", reports)
    with TestClient(api.app) as client:
        assert len(client.get("/models").json()["models"]) == 1
        assert client.get("/reports/unicode.json").json()["message"] == "résultat ✓"
        assert client.get("/reports/broken.json").status_code == 422
        assert client.get("/reports/directory.json").status_code == 404
        assert "directory.json" not in {r["name"] for r in client.get("/reports").json()["reports"]}


def test_real_direct_api_analysis_and_recommendation(tmp_path):
    repo = make_repository(tmp_path)
    with TestClient(api.app) as client:
        response = client.post("/analyse", json={"repo": str(repo)})
        assert response.status_code == 200, response.text
        assert response.json()["discovery"]["test_files"] == ["tests/test_maths.py"]
        response = client.post("/recommend", json={"repo": str(repo), "budget_seconds": 30, "strategy": "dependency_only"})
        assert response.status_code == 200, response.text
        assert response.json()["selected_tests"][0]["test_file"] == "tests/test_maths.py"


def test_analysis_and_dataset_ignore_future_and_dirty_trees(tmp_path):
    repo = make_repository(tmp_path)
    first = resolve_commit(repo)
    (repo / "src/maths.py").write_text("def add(a, b):\n    return b + a\n", encoding="utf-8")
    command(["git", "commit", "-am", "change source"], repo)
    second = resolve_commit(repo)
    (repo / "tests/test_future.py").write_text("from src.maths import add\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "new test in future"], repo)
    (repo / "tests/test_maths.py").write_text("raise RuntimeError('dirty tree')", encoding="utf-8")
    (repo / "tests/test_dirty.py").write_text("raise RuntimeError('untracked')", encoding="utf-8")
    (repo / ".coverage").write_bytes(b"unverified dirty coverage")
    report = cli.analyse(str(repo), second, 10)
    assert report["coverage_evidence"]["raw_file_present"]
    assert not report["coverage_evidence"]["available"]
    assert report["discovery"]["test_files"] == ["tests/test_maths.py"]
    assert report["dependency_graph"]["tests/test_maths.py"] == ["src/maths.py"]
    assert report["history"][0]["sha"] == second
    output = tmp_path / "change.json"
    assert cli.main(["change-report", "--repo", str(repo), "--commit", second, "--output", str(output)]) == 0
    assert json.loads(output.read_text())["directly_affected_tests"] == ["tests/test_maths.py"]
    rows, _ = build_historical_dataset(repo, 10)
    assert {r["test_file"] for r in rows if r["commit_sha"] in {first, second}} == {"tests/test_maths.py"}
    assert all(r["test_file"] != "tests/test_dirty.py" for r in rows)


def test_dataset_follows_one_ancestry_chain_across_merges(tmp_path):
    repo = make_repository(tmp_path)
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, text=True).strip()
    base = resolve_commit(repo)
    command(["git", "commit", "--allow-empty", "-m", "main change"], repo)
    main = resolve_commit(repo)
    command(["git", "checkout", "-b", "topic", base], repo)
    (repo / "tests/test_topic.py").write_text("def test_topic():\n    assert True\n", encoding="utf-8")
    command(["git", "add", "."], repo)
    command(["git", "commit", "-m", "topic test"], repo)
    topic = resolve_commit(repo)
    command(["git", "checkout", branch], repo)
    command(["git", "merge", "--no-ff", "topic", "-m", "merge topic"], repo)
    rows, summary = build_historical_dataset(repo, 20)
    assert topic not in {r["commit_sha"] for r in rows}
    assert {base, main, resolve_commit(repo)} == {r["commit_sha"] for r in rows}
    assert summary["history_scope"] == "first_parent_ancestry"


def test_coverage_cli_forwards_target_setup(tmp_path, monkeypatch):
    repo = make_repository(tmp_path)
    captured = []

    def collect(*args):
        captured.extend(args)
        return {"coverage_mappings": {}}

    monkeypatch.setattr(cli, "collect_coverage", collect)
    assert cli.main(["collect-coverage", "--repo", str(repo), "--output", str(tmp_path / "coverage.json"), "--install-command", "-m pip install custom"]) == 0
    assert captured[5] == "-m pip install custom"
    assert captured[6] == "file"


def test_missing_execution_plan_is_a_cli_error_without_a_traceback(tmp_path, capsys):
    repo = make_repository(tmp_path)
    assert cli.main(["run-selected", "--repo", str(repo), "--recommendation", str(tmp_path / "missing.json")]) == 2
    assert "ChangeGuard error:" in capsys.readouterr().out
