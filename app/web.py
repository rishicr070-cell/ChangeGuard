"""New single-origin ChangeGuard web workspace. Launch with python -m app.main."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from changeguard.config import DATASETS_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, REPOSITORIES_DIR
from changeguard.deployment import active_model_deployment

from .jobs import JobQueue
from .runtime_identity import source_identity

STATIC = Path(__file__).parent / "static"
queue = JobQueue()


def active_scope():
    """Only a completed local training receipt can change the default scope."""
    return active_model_deployment(MODELS_DIR)


DEPLOYMENT = active_scope()
DEFAULT_MODELS = Path(DEPLOYMENT["model_dir"]) if DEPLOYMENT else MODELS_DIR / "calibrated" if (MODELS_DIR / "calibrated").is_dir() else MODELS_DIR
RUNTIME_ID = source_identity(PROJECT_ROOT)


def current_model_directory():
    deployment = active_scope()
    return Path(deployment["model_dir"]) if deployment else MODELS_DIR / "calibrated" if (MODELS_DIR / "calibrated").is_dir() else MODELS_DIR


@asynccontextmanager
async def lifespan(application):
    yield
    for ident in list(queue.jobs):
        queue.cancel(ident)
    queue.executor.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title="ChangeGuard Workspace", lifespan=lifespan)


class JobRequest(BaseModel):
    action: Literal["analyse", "recommend", "execute", "collect", "train", "evaluate"]
    repo: str = ""
    commit: str = "HEAD"
    budget_seconds: float = Field(default=120, gt=0, le=86400, allow_inf_nan=False)
    strategy: Literal[
        "hybrid",
        "risk_aware",
        "top_k",
        "random",
        "dependency_only",
        "coverage_only",
        "history_only",
    ] = "hybrid"
    top_k: int = Field(default=10, ge=1)
    min_risk: float = Field(default=0.05, ge=0, le=1, allow_inf_nan=False)
    unknown_duration_seconds: float = Field(default=10, gt=0, allow_inf_nan=False)
    allow_cold_start: bool = False
    model_dir: str = Field(default_factory=lambda: str(current_model_directory()))
    model_name: str = ""
    dataset_path: str = ""
    coverage_path: str = ""
    outcomes_path: str = ""
    plan_job_id: str = ""
    compare_full: bool = False
    python_mode: Literal["isolated", "current"] = "isolated"
    setup_timeout: int = Field(default=300, ge=1, le=7200)
    full_timeout: int = Field(default=600, ge=1, le=7200)
    install_command: str = "-m pip install -e . pytest"
    test_command: str = "-m pytest"
    history_limit: int = Field(default=4, ge=1, le=100)
    calibration_method: Literal["platt", "isotonic"] = "platt"

    @field_validator("repo", "commit")
    @classmethod
    def normalize_reference(cls, value, info):
        value = value.strip()
        return value or ("HEAD" if info.field_name == "commit" else "")


def safe_report(relative):
    path = (REPORTS_DIR / relative).resolve()
    if (
        not path.is_relative_to(REPORTS_DIR.resolve())
        or path.suffix not in {".json", ".html"}
        or not path.is_file()
    ):
        raise HTTPException(404, "Report not found")
    return path


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ready", "service": "ChangeGuard Workspace",
        "runtime_id": RUNTIME_ID, "project_root": str(PROJECT_ROOT),
    }


@app.get("/api/workspace")
def workspace():
    deployment = active_scope()
    default_models = current_model_directory()
    repositories = [
        {"name": p.name.rsplit("-", 1)[0], "path": str(p)}
        for p in sorted(REPOSITORIES_DIR.glob("*"))
        if p.is_dir() and (p / ".git").exists()
    ]
    models = [
        {
            "name": p.stem,
            "path": str(p),
            "directory": str(p.parent),
            "bytes": p.stat().st_size,
            "calibrated": "calibrated" in p.stem,
        }
        for p in sorted(MODELS_DIR.rglob("*.joblib"))
    ]
    datasets = [
        {"name": p.name, "path": str(p), "bytes": p.stat().st_size}
        for p in sorted(DATASETS_DIR.glob("*.csv"))
    ]
    summary_path = DATASETS_DIR / "swe-bench-expanded.summary.json"
    warnings = []
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        if not isinstance(summary, dict):
            raise ValueError("Dataset summary must contain a JSON object")
    except (ValueError, OSError) as exc:
        summary = {}
        warnings.append(f"Dataset summary could not be read: {exc}")
    if deployment:
        summary = deployment["summary"]
    redirects = {
        str(MODELS_DIR / "phase6-v2"): str(default_models)
    } if default_models != MODELS_DIR and not (MODELS_DIR / "phase6-v2").exists() else {}
    if deployment and default_models != MODELS_DIR / "calibrated":
        redirects[str(MODELS_DIR / "calibrated")] = str(default_models)
    return {
        "repositories": repositories,
        "models": models,
        "datasets": datasets,
        "dataset_summary": summary,
        "default_model_dir": str(default_models),
        "model_directory_redirects": redirects,
        "active_training_scope": {key: deployment.get(key) for key in ("base_fit_repositories", "calibration_repositories", "chronology_verified")} if deployment else {},
        "default_evaluation_report": Path(deployment["evaluation_report"]).resolve().relative_to(REPORTS_DIR.resolve()).as_posix() if deployment else "calibrated/cross-project-calibrated.json",
        "project_root": str(PROJECT_ROOT),
        "warnings": warnings,
    }


@app.post("/api/jobs", status_code=202)
def create_job(request: JobRequest):
    if request.action in {"analyse", "recommend", "collect"} and not request.repo.strip():
        raise HTTPException(422, "A repository is required")
    if request.action == "execute":
        try:
            plan = queue.snapshot(request.plan_job_id)
        except KeyError as exc:
            raise HTTPException(422, "A saved test plan is required") from exc
        if plan["status"] != "completed" or "recommendation" not in plan["result"]:
            raise HTTPException(422, "Choose a completed test plan before execution")
        context = plan.get("context") or {}
        if not all(key in context for key in ("repo", "requested_repo", "requested_commit", "commit_sha")):
            raise HTTPException(422, "Saved plan context is incomplete; build a new test plan")
        if request.repo and request.repo not in {context["repo"], context["requested_repo"]}:
            raise HTTPException(422, "Repository changed; build a new test plan")
        if "commit" in request.model_fields_set and request.commit not in {
            context["requested_commit"], context["commit_sha"]
        }:
            raise HTTPException(422, "Revision changed; build a new test plan")
        for key in (
            "budget_seconds", "strategy", "model_dir", "model_name", "dataset_path",
            "coverage_path", "outcomes_path", "top_k", "min_risk",
            "unknown_duration_seconds", "allow_cold_start",
        ):
            if key in request.model_fields_set and getattr(request, key) != plan["config"].get(key):
                raise HTTPException(422, f"{key} changed; build a new test plan")
    if request.action in {"train", "evaluate"} and not Path(request.dataset_path).is_file():
        raise HTTPException(422, "Choose an existing labelled dataset")
    ident = queue.submit(request.model_dump())
    return queue.snapshot(ident)


@app.get("/api/jobs")
def jobs():
    with queue.lock:
        return [
            {k: v for k, v in job.items() if k not in {"result"}}
            for job in sorted(queue.jobs.values(), key=lambda j: j["created_at"], reverse=True)
        ][:100]


@app.get("/api/jobs/{ident}")
def job(ident: str):
    try:
        return queue.snapshot(ident)
    except KeyError as exc:
        raise HTTPException(404, "Job not found") from exc


@app.post("/api/jobs/{ident}/cancel")
def cancel(ident: str):
    if ident not in queue.jobs:
        raise HTTPException(404, "Job not found")
    queue.cancel(ident)
    return queue.snapshot(ident)


@app.get("/api/jobs/{ident}/files/{name}")
def artifact(ident: str, name: str):
    if ident not in queue.jobs or name not in {
        "analysis.json",
        "change.json",
        "plan.json",
        "execution.json",
        "execution.html",
        "evaluation.json",
        "outcomes.json",
        "outcomes.summary.json",
        "coverage.json",
    }:
        raise HTTPException(404, "Artifact not found")
    path = queue.directory / ident / name
    if not path.is_file():
        raise HTTPException(404, "Artifact not found")
    return FileResponse(path, filename=name)


@app.get("/api/reports")
def reports():
    return [
        {
            "name": p.relative_to(REPORTS_DIR).as_posix(),
            "bytes": p.stat().st_size,
            "modified": p.stat().st_mtime,
        }
        for p in sorted(REPORTS_DIR.rglob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if "workspace" not in p.relative_to(REPORTS_DIR).parts
    ][:200]


@app.get("/api/report")
def report(path: str):
    try:
        return json.loads(safe_report(path).read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise HTTPException(422, f"Cannot read report: {exc}") from exc


app.mount("/assets", StaticFiles(directory=STATIC), name="assets")
