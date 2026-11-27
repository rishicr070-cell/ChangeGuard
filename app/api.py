"""Phase 8/9: FastAPI backend for ChangeGuard."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from changeguard.config import PROJECT_ROOT, REPORTS_DIR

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
    history_limit: int = 50


class ChangeReportRequest(BaseModel):
    repo: str
    commit: str = "HEAD"


class BuildDatasetRequest(BaseModel):
    repo: str
    history_limit: int = 50
    outcomes_path: str | None = None
    coverage_path: str | None = None


class CollectOutcomesRequest(BaseModel):
    repo: str
    history_limit: int = 10
    output_path: str
    install_command: str = "-m pip install -e . pytest"
    test_command: str = "-m pytest"
    timeout: int = 900


class CollectCoverageRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    output_path: str
    test_command: str = "-m pytest"
    timeout: int = 900
    per_test: bool = True


class RecommendRequest(BaseModel):
    repo: str
    commit: str = "HEAD"
    budget_seconds: float = Field(ge=0, allow_inf_nan=False)
    strategy: str = "hybrid"
    top_k: int = Field(default=10, ge=1)
    min_risk: float = Field(default=.05, ge=0, le=1, allow_inf_nan=False)
    unknown_duration_seconds: float = Field(default=10., gt=0, allow_inf_nan=False)
    allow_cold_start: bool = False
    model_name: str | None = None
    seed: int = 42
    dataset_path: str | None = None
    coverage_path: str | None = None
    outcomes_path: str | None = None
    model_dir: str = str(PROJECT_ROOT / "models")


class TrainRequest(BaseModel):
    dataset_path: str


class CrossProjectTrainRequest(BaseModel):
    dataset_path: str


class CalibratedTrainRequest(BaseModel):
    dataset_path: str
    method: str = "isotonic"
    cv: int | None = None


class CalibratedEvalRequest(BaseModel):
    dataset_path: str
    method: str = "isotonic"


class SweBenchDownloadRequest(BaseModel):
    output_path: str
    limit_per_repository: int = 5


class SweBenchBuildRequest(BaseModel):
    records_path: str
    output_path: str


def run_cli_command(args: list[str]) -> tuple[int, str, str]:
    """Run a ChangeGuard CLI command."""
    cmd = [sys.executable, "-m", "changeguard.cli"] + args
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600,
        cwd=PROJECT_ROOT,
    )
    return result.returncode, result.stdout, result.stderr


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
async def root():
    return {
        "name": "ChangeGuard API",
        "version": "0.5.0",
        "description": "Regression test selection for Python repositories",
        "docs": "/docs",
    }


@app.post("/analyse")
async def analyse(request: AnalyseRequest):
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
async def change_report(request: ChangeReportRequest):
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
async def build_dataset(request: BuildDatasetRequest):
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
async def collect_outcomes(request: CollectOutcomesRequest):
    """Collect historical pytest outcomes."""
    code, stdout, stderr = run_cli_command([
        "collect-outcomes",
        "--repo", request.repo,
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
async def collect_coverage(request: CollectCoverageRequest):
    """Collect per-test coverage mappings."""
    args = [
        "collect-coverage",
        "--repo", request.repo,
        "--commit", request.commit,
        "--output", request.output_path,
        "--test-command", request.test_command,
        "--timeout", str(request.timeout),
    ]
    if not request.per_test:
        args.append("--no-per-test")
    code, stdout, stderr = run_cli_command(args)
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/recommend")
async def recommend(request: RecommendRequest):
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
async def train(request: TrainRequest):
    """Train Phase 4 models."""
    code, stdout, stderr = run_cli_command([
        "train",
        "--dataset", request.dataset_path,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/train-cross-project")
async def train_cross_project(request: CrossProjectTrainRequest):
    """Cross-project leave-one-repo-out evaluation."""
    code, stdout, stderr = run_cli_command([
        "train-cross-project",
        "--dataset", request.dataset_path,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/train-calibrated")
async def train_calibrated(request: CalibratedTrainRequest):
    """Train models with probability calibration (Phase 6)."""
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
async def evaluate_calibrated(request: CalibratedEvalRequest):
    """Cross-project evaluation with calibrated models (Phase 6)."""
    code, stdout, stderr = run_cli_command([
        "evaluate-calibrated",
        "--dataset", request.dataset_path,
        "--method", request.method,
    ])
    if code != 0:
        raise HTTPException(status_code=400, detail=error_detail(stdout, stderr))
    return json_or_message(stdout)


@app.post("/download-swe-bench-lite")
async def download_swe_bench_lite(request: SweBenchDownloadRequest):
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
async def build_swe_bench_dataset(request: SweBenchBuildRequest):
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
async def list_reports():
    """List available reports."""
    reports = []
    for f in REPORTS_DIR.glob("*.json"):
        reports.append({
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size,
        })
    return {"reports": reports}


@app.get("/reports/{report_name}")
async def get_report(report_name: str):
    """Get a specific report."""
    report_path = REPORTS_DIR / report_name
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    with open(report_path) as f:
        return json.load(f)


@app.get("/models")
async def list_models():
    """List available model artifacts."""
    models_dir = PROJECT_ROOT / "models"
    models = []
    for f in models_dir.glob("*.joblib"):
        models.append({
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size,
        })
    return {"models": models}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
