"""Compatibility REST API backend for ChangeGuard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from changeguard.config import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR
from changeguard.runner import stop_process_tree

app = FastAPI(
    title="ChangeGuard API",
    description="Regression test selection for Python repositories",
    version="0.5.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyseRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    history_limit: int = Field(default=50, ge=1)


class ChangeReportRequest(BaseModel):
    repo: str
    commit: str = "HEAD"


class BuildDatasetRequest(BaseModel):
    repo: str
    history_limit: int = Field(default=50, ge=1)
    outcomes_path: str | None = None
    coverage_path: str | None = None


class CollectOutcomesRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    history_limit: int = Field(default=10, ge=1)
    output_path: str
    install_command: str = "-m pip install -e . pytest"
    test_command: str = "-m pytest"
    timeout: int = Field(default=900, gt=0)


class CollectCoverageRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    output_path: str
    install_command: str | None = None
    test_command: str = "-m pytest"
    timeout: int = Field(default=900, gt=0)
    per_test: bool = True
    context_granularity: Literal["file", "test"] = "file"


class RecommendRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    budget_seconds: float = Field(ge=0, allow_inf_nan=False)
    strategy: Literal["hybrid", "risk_aware", "top_k", "random", "dependency_only", "coverage_only", "history_only"] = "hybrid"
    top_k: int = Field(default=10, ge=1)
    min_risk: float = Field(default=.05, ge=0, le=1, allow_inf_nan=False)
    unknown_duration_seconds: float = Field(default=10., gt=0, allow_inf_nan=False)
    allow_cold_start: bool = False
    model_name: str | None = None
    seed: int = 42
    dataset_path: str | None = None
    coverage_path: str | None = None
    outcomes_path: str | None = None
    model_dir: str = str(MODELS_DIR)


class TrainRequest(BaseModel):
    dataset_path: str


class CrossProjectTrainRequest(BaseModel):
    dataset_path: str


class CalibratedTrainRequest(BaseModel):
    dataset_path: str
    method: Literal["isotonic", "platt"] = "isotonic"
    cv: int | None = None


class CalibratedEvalRequest(BaseModel):
    dataset_path: str
    method: Literal["isotonic", "platt"] = "isotonic"


class SweBenchDownloadRequest(BaseModel):
    output_path: str
    limit_per_repository: int = Field(default=5, ge=1)


class SweBenchBuildRequest(BaseModel):
    records_path: str
    output_path: str


def run_cli_command(args: list[str]) -> tuple[int, str, str]:
    """Run a CLI child with UTF-8 output and bounded process-tree lifetime."""
    cmd = [sys.executable, "-m", "changeguard.cli"] + args
    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", cwd=PROJECT_ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
    except OSError as exc:
        raise HTTPException(503, f"Could not start CLI: {exc}") from exc
    try:
        stdout, stderr = process.communicate(timeout=600)
    except subprocess.TimeoutExpired as exc:
        stop_process_tree(process)
        process.communicate()
        raise HTTPException(504, "CLI exceeded the 600-second request timeout; process tree stopped") from exc
    return process.returncode, stdout, stderr


def json_or_message(stdout: str) -> dict[str, Any]:
    """Preserve CLI status output instead of failing to decode it as JSON."""
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        return {"message": stdout.strip()}


def error_detail(stdout: str, stderr: str) -> str:
    """Return non-empty error output from either stderr or stdout."""
    parts = [part.strip() for part in (stderr, stdout) if part and part.strip()]
    return "\n".join(parts) if parts else "Command failed without output."


@app.get("/")
def root():
    return {
        "name": "ChangeGuard API",
        "version": "0.5.0",
        "description": "Regression test selection for Python repositories",
        "docs": "/docs",
    }


@app.post("/analyse")
def analyse(request: AnalyseRequest):
    """Analyse a repository without running tests."""
    code, stdout, stderr = run_cli_command([
        "analyse",
        "--repo", request.repo,
        "--commit", request.commit,
        "--history-limit", str(request.history_limit),
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/change-report")
def change_report(request: ChangeReportRequest):
    """Generate change-aware impact report for a commit."""
    code, stdout, stderr = run_cli_command([
        "change-report",
        "--repo", request.repo,
        "--commit", request.commit,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/build-dataset")
def build_dataset(request: BuildDatasetRequest):
    """Build historical commit-test dataset."""
    args = [
        "build-dataset",
        "--repo", request.repo,
        "--history-limit", str(request.history_limit),
    ]
    if request.outcomes_path:
        args.extend(["--outcomes", request.outcomes_path])
    if request.coverage_path:
        args.extend(["--coverage", request.coverage_path])

    code, stdout, stderr = run_cli_command(args)
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return {"message": stdout}


@app.post("/collect-outcomes")
def collect_outcomes(request: CollectOutcomesRequest):
    """Collect historical pytest outcomes."""
    code, stdout, stderr = run_cli_command([
        "collect-outcomes",
        "--repo", request.repo,
        "--commit", request.commit,
        "--history-limit", str(request.history_limit),
        "--output", request.output_path,
        "--install-command", request.install_command,
        "--test-command", request.test_command,
        "--timeout", str(request.timeout),
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/collect-coverage")
def collect_coverage(request: CollectCoverageRequest):
    """Collect per-test coverage mappings."""
    args = [
        "collect-coverage",
        "--repo", request.repo,
        "--commit", request.commit,
        "--output", request.output_path,
        "--test-command", request.test_command,
        "--timeout", str(request.timeout),
        "--context-granularity", request.context_granularity,
    ]
    if not request.per_test:
        args.append("--no-per-test")
    if request.install_command:
        args.extend(["--install-command", request.install_command])
    code, stdout, stderr = run_cli_command(args)
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/recommend")
def recommend(request: RecommendRequest):
    """Recommend tests within a CI time budget."""
    args = [
        "recommend",
        "--repo", request.repo,
        "--commit", request.commit,
        "--budget-seconds", str(request.budget_seconds),
        "--model-dir", request.model_dir,
    ]
    if request.dataset_path:
        args.extend(["--dataset", request.dataset_path])
    if request.coverage_path:
        args.extend(["--coverage", request.coverage_path])
    if request.outcomes_path:
        args.extend(["--outcomes", request.outcomes_path])
    args.extend(["--strategy", request.strategy, "--top-k", str(request.top_k),
                 "--min-risk", str(request.min_risk), "--unknown-duration-seconds", str(request.unknown_duration_seconds),
                 "--seed", str(request.seed)])
    if request.allow_cold_start:
        args.append("--allow-cold-start")
    if request.model_name:
        args.extend(["--model-name", request.model_name])

    code, stdout, stderr = run_cli_command(args)
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/train")
def train(request: TrainRequest):
    """Train baseline classifiers."""
    code, stdout, stderr = run_cli_command([
        "train",
        "--dataset", request.dataset_path,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/train-cross-project")
def train_cross_project(request: CrossProjectTrainRequest):
    """Cross-project leave-one-repo-out evaluation."""
    code, stdout, stderr = run_cli_command([
        "train-cross-project",
        "--dataset", request.dataset_path,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/train-calibrated")
def train_calibrated(request: CalibratedTrainRequest):
    """Train models with probability calibration."""
    args = [
        "train-calibrated",
        "--dataset", request.dataset_path,
        "--method", request.method,
    ]
    if request.cv is not None:
        args.extend(["--cv", str(request.cv)])
    code, stdout, stderr = run_cli_command(args)
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/evaluate-calibrated")
def evaluate_calibrated(request: CalibratedEvalRequest):
    """Cross-project evaluation with calibrated models."""
    code, stdout, stderr = run_cli_command([
        "evaluate-calibrated",
        "--dataset", request.dataset_path,
        "--method", request.method,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/download-swe-bench-lite")
def download_swe_bench_lite(request: SweBenchDownloadRequest):
    """Download SWE-bench Lite dataset."""
    code, stdout, stderr = run_cli_command([
        "download-swe-bench-lite",
        "--output", request.output_path,
        "--limit-per-repository", str(request.limit_per_repository),
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/build-swe-bench-dataset")
def build_swe_bench_dataset(request: SweBenchBuildRequest):
    """Build SWE-bench supervised dataset."""
    code, stdout, stderr = run_cli_command([
        "build-swe-bench-dataset",
        "--records", request.records_path,
        "--output", request.output_path,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.get("/reports")
def list_reports():
    """List available reports."""
    reports = []
    for f in REPORTS_DIR.glob("*.json"):
        if not f.is_file():
            continue
        reports.append({
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size,
        })
    return {"reports": reports}


@app.get("/reports/{report_name}")
def get_report(report_name: str):
    """Get a specific report."""
    report_path = REPORTS_DIR / report_name
    report_path = report_path.resolve()
    if not report_path.is_relative_to(REPORTS_DIR.resolve()) or report_path.suffix != ".json" or not report_path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise HTTPException(422, f"Cannot read report: {exc}") from exc


@app.get("/models")
def list_models():
    """List available model artifacts."""
    models_dir = MODELS_DIR
    models = []
    for f in models_dir.rglob("*.joblib"):
        models.append({
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size,
        })
    return {"models": models}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
