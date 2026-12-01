"""Command-line entry point for ChangeGuard analysis."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .benchmark_builder import build_swe_bench_dataset, export_swe_bench_lite
from .benchmark_ingester import benchmark_outcomes
from .change_analyser import build_change_report
from .config import (
    DATASETS_DIR,
    DEFAULT_HISTORY_LIMIT,
    METADATA_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from .config_manager import ChangeGuardConfig, load_config, reset_active, set_active
from .coverage_collector import collect_coverage
from .dependency_analyser import (
    direct_test_relationships,
    infer_test_relationships,
)
from .feature_builder import build_historical_dataset, write_dataset
from .git_analyser import commit_details, history, resolve_commit
from .git_snapshot import python_snapshot
from .model import (
    evaluate_cross_project_with_calibration,
    train_and_compare,
    train_cross_project,
    train_with_calibration,
)
from .outcome_collector import collect_outcomes
from .repo_analyser import open_repository
from .selector import STRATEGIES, recommend_tests
from .utils import ChangeGuardError, stable_id, write_json


def analyse(repo: str, commit: str, history_limit: int) -> dict[str, object]:
    repository = open_repository(repo)
    sha = resolve_commit(repository.path, commit)
    sources, tests, graph = python_snapshot(repository.path, sha)
    coverage_file = repository.path / ".coverage"
    report = {
        "report_version": "repository-analysis-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repository": {"path": str(repository.path), "source": repository.source, "cloned_this_run": repository.cloned},
        "commit": commit_details(repository.path, sha),
        "discovery": {"source_files": sources, "test_files": tests, "source_file_count": len(sources), "test_file_count": len(tests)},
        "dependency_graph": graph,
        "direct_test_relationships": direct_test_relationships(tests, graph),
        "source_to_test_relationships": infer_test_relationships(sources, tests, graph),
        "coverage_evidence": {
            "available": False,
            "raw_file_present": coverage_file.exists(),
            "path": str(coverage_file) if coverage_file.exists() else None,
            "note": "This inspection does not collect or validate coverage mappings. A raw coverage file is not revision-validated evidence; no target tests were run.",
        },
        "history": history(repository.path, history_limit, sha),
        "limitations": [
            "Static import analysis is best effort and does not resolve dynamic imports.",
            "No tests were run and no historical test outcomes were inferred.",
            "Use change-report for changed symbols, collect-coverage for runtime mappings, and recommend for test selection.",
        ],
    }
    metadata_path = METADATA_DIR / f"{stable_id(str(repository.path))}.json"
    write_json(metadata_path, report)
    report["repository"]["metadata_file"] = str(metadata_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="changeguard", description="ChangeGuard: regression test selection for Python repositories.")
    parser.add_argument("--config", type=Path, help="Explicit YAML configuration")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyse_parser = subparsers.add_parser("analyse", help="inspect repository, commit, history, and imports")
    analyse_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    analyse_parser.add_argument("--commit", default="HEAD", help="Commit SHA or revision to inspect (default: HEAD)")
    analyse_parser.add_argument("--history-limit", type=int, default=DEFAULT_HISTORY_LIMIT, help="Number of recent commits to include")
    analyse_parser.add_argument("--output", type=Path, help="Optional JSON report path")

    change_parser = subparsers.add_parser("change-report", help="analyse one commit and trace affected tests without running them")
    change_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    change_parser.add_argument("--commit", default="HEAD", help="Commit SHA or revision to inspect (default: HEAD)")
    change_parser.add_argument("--output", type=Path, help="Optional JSON report path")

    dataset_parser = subparsers.add_parser("build-dataset", help="build a chronological, ML-ready commit-test dataset")
    dataset_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    dataset_parser.add_argument("--history-limit", type=int, default=50, help="Number of newest commits to process")
    dataset_parser.add_argument("--outcomes", type=Path, help="Optional CI/manual outcome JSON; absent outcomes activate dependency-only fallback")
    dataset_parser.add_argument("--coverage", type=Path, help="Optional coverage mapping JSON from collect-coverage")
    dataset_parser.add_argument("--output", type=Path, help="CSV destination; default is data/datasets/")

    train_parser = subparsers.add_parser("train", help="train and compare classifiers from a labelled chronological dataset")
    train_parser.add_argument("--dataset", required=True, type=Path, help="CSV produced by build-dataset with real historical outcomes")

    cross_train_parser = subparsers.add_parser("train-cross-project", help="leave-one-repository-out evaluation for a multi-repository labelled dataset")
    cross_train_parser.add_argument("--dataset", required=True, type=Path, help="CSV produced by build-swe-bench-dataset or another multi-repository source")

    collect_parser = subparsers.add_parser("collect-outcomes", help="run pytest for historical commits in isolated worktrees")
    collect_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    collect_parser.add_argument("--history-limit", type=int, default=10, help="Number of recent commits to collect")
    collect_parser.add_argument("--commit", default="HEAD", help="Tip of the historical window to collect")
    collect_parser.add_argument("--output", required=True, type=Path, help="Outcome JSON destination")
    collect_parser.add_argument("--install-command", default=None, help="Arguments after venv Python used to install dependencies")
    collect_parser.add_argument("--test-command", default=None, help="Arguments after venv Python used to run pytest")
    collect_parser.add_argument("--timeout", type=int, default=900, help="Timeout in seconds per setup or test command")

    coverage_parser = subparsers.add_parser("collect-coverage", help="run pytest with coverage for a commit to build per-test coverage mappings")
    coverage_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    coverage_parser.add_argument("--commit", default="HEAD", help="Commit SHA or revision to inspect (default: HEAD)")
    coverage_parser.add_argument("--output", required=True, type=Path, help="Coverage mapping JSON destination")
    coverage_parser.add_argument("--install-command", default=None, help="Arguments after venv Python used to install target dependencies")
    coverage_parser.add_argument("--test-command", default=None, help="Arguments after venv Python used to run pytest")
    coverage_parser.add_argument("--timeout", type=int, default=900, help="Timeout in seconds for test command")
    coverage_parser.add_argument("--context-granularity", choices=("file", "test"), default="file", help="File contexts scale to parameterized suites; test contexts retain individual case attribution")
    coverage_parser.add_argument("--per-test", action="store_true", default=True, help="Legacy compatibility flag; use --context-granularity to choose attribution")
    coverage_parser.add_argument("--no-per-test", action="store_false", dest="per_test", help="Legacy compatibility flag; use --context-granularity to choose attribution")

    recommend_parser = subparsers.add_parser("recommend", help="recommend tests to run within a CI time budget")
    recommend_parser.add_argument("--repo", required=True, help="Local Git repository path or public Git URL")
    recommend_parser.add_argument("--commit", default="HEAD", help="Commit SHA or revision to inspect (default: HEAD)")
    recommend_parser.add_argument("--budget-seconds", type=float, default=None, help="CI time budget; defaults to configured budget")
    recommend_parser.add_argument("--dataset", type=Path, help="Optional dataset CSV for historical features")
    recommend_parser.add_argument("--coverage", type=Path, help="Optional coverage mapping JSON from collect-coverage")
    recommend_parser.add_argument("--outcomes", type=Path, help="Optional historical outcomes JSON")
    recommend_parser.add_argument("--model-dir", type=Path, default=None, help="Directory with trained model artifacts")
    recommend_parser.add_argument("--output", type=Path, help="Optional JSON report path")
    recommend_parser.add_argument("--strategy", choices=STRATEGIES, default="hybrid")
    recommend_parser.add_argument("--top-k", type=int, default=10)
    recommend_parser.add_argument("--min-risk", type=float, default=.05)
    recommend_parser.add_argument("--unknown-duration-seconds", type=float, default=10., help="Fallback estimate per test file; actual execution may differ")
    recommend_parser.add_argument("--allow-cold-start", action="store_true", help="Explicitly allow ML without repository test history")
    recommend_parser.add_argument("--model-name", help="Explicit artifact stem to use from model directory")
    recommend_parser.add_argument("--seed", type=int, default=42, help="Reproducible random-baseline seed")

    benchmark_parser = subparsers.add_parser("import-benchmark-outcomes", help="convert SWE-bench-style JSONL labels to ChangeGuard outcomes")
    benchmark_parser.add_argument("--records", required=True, type=Path, help="SWE-bench-style JSONL export")
    benchmark_parser.add_argument("--output", required=True, type=Path, help="ChangeGuard outcomes JSON destination")
    benchmark_parser.add_argument("--repository", help="Optional owner/repository filter")

    download_parser = subparsers.add_parser("download-swe-bench-lite", help="download a bounded SWE-bench Lite JSONL export")
    download_parser.add_argument("--output", required=True, type=Path, help="JSONL destination")
    download_parser.add_argument("--limit-per-repository", type=int, default=5, help="Maximum tasks retained per repository")

    build_benchmark_parser = subparsers.add_parser("build-swe-bench-dataset", help="build model rows from real SWE-bench patches and labels")
    build_benchmark_parser.add_argument("--records", required=True, type=Path, help="SWE-bench Lite JSONL export")
    build_benchmark_parser.add_argument("--output", required=True, type=Path, help="CSV destination")

    # Config management
    execution = subparsers.add_parser("run-selected", help="Explicitly execute a saved plan with an adaptive wall-clock deadline")
    execution.add_argument("--repo", required=True)
    execution.add_argument("--commit", default="HEAD")
    execution.add_argument("--recommendation", type=Path, required=True)
    execution.add_argument("--output", type=Path, default=REPORTS_DIR / "execution.json")
    execution.add_argument("--budget-seconds", type=float)
    execution.add_argument("--compare-full", action="store_true", help="Also execute a fresh full suite for measured comparison")
    execution.add_argument("--full-timeout", type=float, default=300)
    execution.add_argument("--setup-timeout", type=float, default=300)
    execution.add_argument("--install-command", default=None)
    execution.add_argument("--test-command", default=None)
    execution.add_argument("--python", type=Path, help="Explicit existing interpreter; otherwise creates an isolated venv")
    execution.add_argument("--outcomes", type=Path, help="Prior runs used for measured median/p95 duration estimates")
    execution.add_argument("--no-adaptive", action="store_true")

    config_parser = subparsers.add_parser("config", help="manage ChangeGuard configuration")
    config_subparsers = config_parser.add_subparsers(dest="config_command", required=True)

    config_init = config_subparsers.add_parser("init", help="create a default .changeguard.yml in the current directory")
    config_init.add_argument("--global", action="store_true", dest="global_config", help="Create global config at ~/.changeguard.yml instead")

    config_show = config_subparsers.add_parser("show", help="display effective configuration")
    config_show.add_argument("--repo", type=Path, help="Repository path to show effective config for")

    # Calibration and independent evaluation
    calibrate_parser = subparsers.add_parser("train-calibrated", help="train models with probability calibration")
    calibrate_parser.add_argument("--dataset", required=True, type=Path, help="CSV produced by build-dataset with real historical outcomes")
    calibrate_parser.add_argument("--method", choices=["isotonic", "platt"], default=None, help="Calibration method")
    calibrate_parser.add_argument("--model-dir", type=Path, default=None)
    calibrate_parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR)
    calibrate_parser.add_argument("--cv", type=int, default=None, help="Unsupported legacy option; omit it and use temporal train/validation/test splits")

    eval_calibrated_parser = subparsers.add_parser("evaluate-calibrated", help="cross-project evaluation with calibrated models")
    eval_calibrated_parser.add_argument("--dataset", required=True, type=Path, help="CSV produced by build-swe-bench-dataset or another multi-repository source")
    eval_calibrated_parser.add_argument("--method", choices=["isotonic", "platt"], default=None, help="Calibration method")
    eval_calibrated_parser.add_argument("--model-dir", type=Path, default=None)
    eval_calibrated_parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR)

    for child in subparsers.choices.values():
        child.add_argument("--config", type=Path, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = None
    try:
        repo = getattr(args, "repo", None)
        repository_path = open_repository(str(repo)).path if repo and args.command != "config" else (repo if isinstance(repo, Path) else None)
        config = load_config(getattr(args, "config", None), repository_path)
        token = set_active(config)
        for key, value in (("install_command", config.repository.install_command),
                           ("test_command", config.repository.test_command),
                           ("method", config.model.calibration_method)):
            if hasattr(args, key) and getattr(args, key) is None:
                setattr(args, key, value)
        # Evaluation is read-only unless an export directory is explicit.
        if hasattr(args, "model_dir") and args.model_dir is None and args.command != "evaluate-calibrated":
            if args.command == "train-calibrated":
                from .deployment import candidate_model_directory
                args.model_dir = candidate_model_directory()
            else:
                path = Path(config.model.model_dir).expanduser()
                args.model_dir = (repository_path / path if repository_path and not path.is_absolute() else path).resolve()
        if args.command == "recommend" and args.budget_seconds is None:
            args.budget_seconds = config.budget.default_budget_seconds
        budget = getattr(args, "budget_seconds", None)
        if budget is not None and not config.budget.min_budget_seconds <= budget <= config.budget.max_budget_seconds:
            raise ValueError("Budget is outside the configured minimum/maximum")
        return _execute(args)
    except (ChangeGuardError, ValueError, OSError) as exc:
        print(f"ChangeGuard error: {exc}")
        return 2
    finally:
        if token is not None:
            reset_active(token)


def _execute(args) -> int:
    try:
        if args.command == "run-selected":
            from .evaluator import run_execution
            repository = open_repository(args.repo)
            recommendation = json.loads(args.recommendation.read_text(encoding="utf-8"))
            report = run_execution(repository.path, args.commit, recommendation, args.output,
                args.budget_seconds, args.compare_full, args.full_timeout, args.setup_timeout,
                args.install_command, args.test_command, args.python, args.outcomes, not args.no_adaptive)
            print(f"Saved measured execution to {report['report_path']}")
            print(f"Saved HTML comparison to {report['html_report_path']}")
            if any(r["outcome"] == "failed" for r in report["selected_run"]["outcomes"].values()):
                return 1
            if report["selected_run"]["stop_reason"] == "pytest_infrastructure_or_collection_error":
                return 2
            return 0
        elif args.command == "analyse":
            report = analyse(args.repo, args.commit, args.history_limit)
        elif args.command == "change-report":
            repository = open_repository(args.repo)
            sha = resolve_commit(repository.path, args.commit)
            sources, tests, graph = python_snapshot(repository.path, sha)
            report = build_change_report(repository.path, sha, sources, tests, graph)
        elif args.command == "build-dataset":
            repository = open_repository(args.repo)
            rows, summary = build_historical_dataset(repository.path, args.history_limit, args.outcomes, args.coverage)
            destination = args.output or DATASETS_DIR / f"{stable_id(str(repository.path))}-historical.csv"
            summary_path = destination.with_suffix(".summary.json")
            write_dataset(rows, summary, destination, summary_path)
            print(f"Saved dataset to {destination}")
            print(f"Saved dataset summary to {summary_path}")
            return 0
        elif args.command == "collect-outcomes":
            repository = open_repository(args.repo)
            report = collect_outcomes(repository.path, args.history_limit, args.output, args.install_command, args.test_command, args.timeout, args.commit)
            print(f"Saved outcomes to {report['outcomes_path']}")
            print(f"Saved collection summary to {report['summary_path']}")
            return 0
        elif args.command == "collect-coverage":
            repository = open_repository(args.repo)
            report = collect_coverage(repository.path, args.commit, args.test_command, args.timeout, args.per_test, args.install_command, args.context_granularity)
            output_path = args.output
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
            print(f"Saved coverage mapping to {output_path}")
            return 0
        elif args.command == "recommend":
            repository = open_repository(args.repo)
            result = recommend_tests(
                repository.path,
                args.commit,
                args.budget_seconds,
                args.model_dir,
                args.dataset,
                args.coverage,
                args.outcomes,
                strategy=args.strategy, top_k=args.top_k, min_risk=args.min_risk,
                unknown_duration_seconds=args.unknown_duration_seconds,
                allow_cold_start=args.allow_cold_start, model_name=args.model_name, seed=args.seed,
            )
            report = {
                "commit": args.commit,
                "commit_sha": commit_details(repository.path, args.commit)["sha"],
                "budget_seconds": args.budget_seconds,
                "selection_method": result.selection_method,
                "scoring_mode": result.scoring_mode,
                "selected_tests": [
                    {
                        "test_file": c.test_file,
                        "risk_score": c.risk_score,
                        "estimated_duration": c.estimated_duration,
                        "dependency_distance": c.dependency_distance,
                        "is_direct_candidate": c.is_direct_candidate,
                        "is_indirect_candidate": c.is_indirect_candidate,
                        "coverage_fraction": c.coverage_fraction,
                        "historical_failure_rate": c.historical_failure_rate,
                        "cochange_frequency": c.cochange_frequency,
                        "explanation": c.explanation_parts,
                        "duration_source": c.duration_source,
                        "estimated_process_overhead_seconds": c.estimated_process_overhead_seconds,
                        "scoring_mode": c.scoring_mode,
                        "predicted_failure_probability": c.failure_probability,
                        "calibrated": c.is_calibrated,
                        "low_history_warning": c.low_history,
                        "is_ood": c.is_ood,
                        "distribution_score": c.distribution_score,
                        "calibration_summary": c.calibration_summary,
                    }
                    for c in result.selected_tests
                ],
                "total_estimated_time": result.total_estimated_time,
                "regression_recall_estimate": result.regression_recall_estimate,
                "precision_estimate": result.precision_estimate,
                "selected_score_share": result.selected_score_share,
                "mean_selected_score": result.mean_selected_score,
                "warnings": result.warnings,
                "explanations": result.explanations,
                "metrics_note": "Score summaries are not measured regression recall or precision. Those metrics require selected/full-suite outcomes.",
                "unselected_count": result.unselected_count,
            }
            if getattr(args, "output", None):
                write_json(args.output, report)
                print(f"Saved recommendation to {args.output}")
            else:
                print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        elif args.command == "import-benchmark-outcomes":
            report = benchmark_outcomes(args.records, args.output, args.repository)
            print(f"Imported {report['records_imported']} benchmark records into {report['outcomes_path']}")
            return 0
        elif args.command == "download-swe-bench-lite":
            report = export_swe_bench_lite(args.output, args.limit_per_repository)
            print(f"Downloaded {report['records']} records across {report['repositories']} repositories to {report['path']}")
            return 0
        elif args.command == "build-swe-bench-dataset":
            report = build_swe_bench_dataset(args.records, DATASETS_DIR.parent / "repositories", args.output)
            print(f"Built {report['row_count']} rows from {report['task_count']} tasks across {report['repository_count']} repositories")
            return 0
        elif args.command == "train-cross-project":
            report = train_cross_project(args.dataset, REPORTS_DIR, PROJECT_ROOT / "models")
            print(f"Completed {report['evaluated_fold_count']} held-out repository folds.")
            print(f"Saved cross-project comparison to {report['report_path']}")
            return 0
        elif args.command == "train-calibrated":
            report = train_with_calibration(args.dataset, args.model_dir, args.report_dir, args.method, args.cv)
            print(f"Saved calibrated evaluation to {report['report_path']}")
            return 0
        elif args.command == "evaluate-calibrated":
            report = evaluate_cross_project_with_calibration(args.dataset, args.report_dir, args.model_dir, args.method)
            print(f"Completed {report['evaluated_fold_count']} held-out repository folds.")
            print(f"Saved calibrated cross-project evaluation to {report['report_path']}")
            return 0
        elif args.command == "config":
            if args.config_command == "init":
                if args.global_config:
                    config_path = Path.home() / ".changeguard.yml"
                else:
                    config_path = Path.cwd() / ".changeguard.yml"
                config = ChangeGuardConfig()
                config.save(config_path)
                print(f"Created default configuration at {config_path}")
                return 0
            elif args.config_command == "show":
                config = load_config(repo_path=args.repo)
                import yaml
                data = {
                    "repository": config.repository.__dict__,
                    "budget": config.budget.__dict__,
                    "model": config.model.__dict__,
                    "cache": config.cache.__dict__,
                    "telemetry": config.telemetry.__dict__,
                    "language": config.language,
                    "framework": config.framework,
                }
                print(yaml.dump(data, default_flow_style=False, sort_keys=False))
                return 0
        else:
            report = train_and_compare(args.dataset, MODELS_DIR, REPORTS_DIR)
    except (ChangeGuardError, ValueError, OSError) as exc:
        print(f"ChangeGuard error: {exc}")
        return 2
    if getattr(args, "output", None):
        write_json(args.output, report)
        print(f"Saved ChangeGuard report to {args.output}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
