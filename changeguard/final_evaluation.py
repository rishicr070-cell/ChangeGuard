"""Reproducible final study: measured trials, explicit exclusions and exports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import platform
import random
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .artifacts import load_artifact
from .config_manager import load_config, reset_active, set_active
from .evaluation_provenance import validate_held_out
from .evaluator import compare_runs, run_execution
from .git_analyser import resolve_commit
from .repo_analyser import open_repository
from .runner import execution_workspace, full_suite
from .selector import build_candidates, greedy_knapsack_selection
from .utils import stable_id, write_json

METHODS = (
    "full_suite",
    "random",
    "dependency_only",
    "coverage_only",
    "history_only",
    "ml_only",
    "hybrid",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_manifest(manifest):
    if manifest.get("schema_version") != 1 or not manifest.get("cases"):
        raise ValueError("A version-1 manifest with cases is required")
    if (
        isinstance(manifest.get("repetitions", 1), bool)
        or not isinstance(manifest.get("repetitions", 1), int)
        or not 1 <= manifest.get("repetitions", 1) <= 20
    ):
        raise ValueError("repetitions must be an integer from 1 to 20")
    seeds = manifest.get("random_seeds", [17, 42, 91])
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Random seeds must be distinct integers")
    keys = []
    for case in manifest["cases"]:
        if not case.get("repository_id") or not case.get("repo"):
            raise ValueError("Each case needs repository_id and repo")
        commit = case.get("commit", "")
        if len(commit) not in {40, 64} or any(c not in "0123456789abcdef" for c in commit):
            raise ValueError("Evaluation revisions must be immutable full commit SHAs")
        budget = case.get("budget_seconds", 120)
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(budget)
            or budget <= 0
        ):
            raise ValueError("Each budget must be finite and positive")
        keys.append((case["repository_id"], commit))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate repository/commit cases are not independent observations")


def manifest_input(base, value):
    if not value:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def verified_model(path, repository_id, target_date):
    if path is None or not path.is_file():
        raise ValueError("Required trained model artifact is missing")
    bundle = load_artifact(path)
    if not isinstance(bundle, dict):
        raise ValueError("Unsupported model artifact")
    from .model import FEATURE_COLUMNS

    if bundle.get("features") != FEATURE_COLUMNS:
        raise ValueError("Model feature schema is incompatible")
    estimator = bundle.get("pipeline", bundle.get("calibrated_model"))
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Model has no supported probability estimator")
    validate_held_out(bundle, repository_id, target_date)
    return {path.stem: path}


def pure_ml_pool(repo, sha, model_path, pool, coverage, outcomes):
    """Research baseline: raw calibrated ranking, explicitly without abstention."""
    from .calibration import checked_probabilities
    from .feature_builder import build_commit_feature_rows
    from .model import _matrix
    from .selector import _predict_risk_scores, _prior_coverage

    bundle = load_artifact(model_path)
    rows = build_commit_feature_rows(repo, sha, None, outcomes)
    _, fractions, _ = _prior_coverage(repo, sha, coverage)
    for row in rows:
        row["coverage_for_changed_code"] = fractions.get(row["test_file"])
    probabilities = checked_probabilities(_predict_risk_scores(bundle, _matrix(rows)), len(rows))
    scores = {
        row["test_file"]: float(score) for row, score in zip(rows, probabilities, strict=True)
    }
    return [
        replace(
            candidate,
            risk_score=scores[candidate.test_file],
            failure_probability=scores[candidate.test_file],
            scoring_mode="research_ml_only_without_abstention",
            is_calibrated=bundle.get("calibration", {}).get("method") in {"platt", "isotonic"},
            is_direct_candidate=False,
            is_indirect_candidate=False,
            coverage_fraction=0,
            historical_failure_rate=None,
        )
        for candidate in pool
    ]


def reference_inventory_pool(pool, reference):
    """Use reference identities only; labels/durations never influence ranking."""
    from .feature_builder import _outcomes_by_test_file
    identities = {name: {"outcome": "passed"} for name in reference["outcomes"]}
    files = set(_outcomes_by_test_file({"inventory": identities}, [c.test_file for c in pool])["inventory"])
    return [candidate for candidate in pool if candidate.test_file in files]


def independent_summary(trials):
    """Average repetitions within a commit, then commits within repositories."""
    result = {}
    for method in METHODS:
        rows = [r for r in trials if r["method"] == method]
        valid = [r for r in rows if r.get("comparison", {}).get("comparison_valid")]
        entry = {
            "attempted_trials": len(rows),
            "valid_trials": len(valid),
            "unavailable_trials": sum(r["status"] == "unavailable" for r in rows),
            "failed_or_invalid_trials": sum(r["status"] in {"failed", "invalid"} for r in rows),
            "independent_repositories": len({r["repository_id"] for r in valid}),
            "metrics": {},
        }
        for metric in ("regression_recall", "test_reduction", "time_saved_fraction"):
            cases = {}
            for row in valid:
                value = row["comparison"].get(metric)
                if value is not None:
                    cases.setdefault((row["repository_id"], row["commit_sha"]), []).append(value)
            repositories = {}
            for (repo, _), values in cases.items():
                repositories.setdefault(repo, []).append(statistics.mean(values))
            values = [statistics.mean(v) for v in repositories.values()]
            interval = None
            if len(values) >= 3:
                rng = np.random.default_rng(42)
                draws = rng.choice(values, size=(1000, len(values)), replace=True).mean(axis=1)
                interval = np.quantile(draws, [0.025, 0.975]).tolist()
            entry["metrics"][metric] = {
                "repository_macro_mean": statistics.mean(values) if values else None,
                "repository_bootstrap_95pct": interval,
                "contributing_repositories": len(values),
                "contributing_cases": len(cases),
            }
        result[method] = entry
    return result


def chart_svg(summary, metric="time_saved_fraction"):
    """Standalone research figure, including missing data and actual cluster CIs."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with plt.rc_context({"svg.hashsalt": "changeguard-final-study", "font.size": 10}):
        fig, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
        values = [summary[name]["metrics"][metric] for name in METHODS]
        for i, item in enumerate(values):
            mean = item["repository_macro_mean"]
            if mean is None:
                axis.text(
                    0.02,
                    i,
                    "Unavailable",
                    color="#777",
                    va="center",
                    transform=axis.get_yaxis_transform(),
                )
            else:
                interval = item["repository_bootstrap_95pct"]
                errors = (
                    [[max(0.0, mean - interval[0])], [max(0.0, interval[1] - mean)]]
                    if interval
                    else None
                )
                axis.barh(
                    i, mean, color="#557e52" if mean >= 0 else "#bb6555", xerr=errors, capsize=3
                )
        axis.set_yticks(
            range(len(METHODS)),
            [
                name + " (n=" + str(v["contributing_repositories"]) + ")"
                for name, v in zip(METHODS, values, strict=True)
            ],
        )
        axis.set_ylim(len(METHODS)-.4, -.6)
        axis.axvline(0, color="#555", linewidth=0.8)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlabel("Repository macro mean; n = contributing repositories; whiskers = 95% repository bootstrap CI")
        axis.set_title(
            "Observed failure recall"
            if metric == "regression_recall"
            else "Measured time saved (negative means slower than full suite)"
        )
        axis.spines[["top", "right"]].set_visible(False)
        stream = io.StringIO()
        fig.savefig(stream, format="svg", metadata={"Date": None})
        plt.close(fig)
        return stream.getvalue()


def export_report(output, report):
    write_json(output / "final-evaluation.json", report)
    columns = [
        "repository_id",
        "commit_sha",
        "method",
        "repetition",
        "seed",
        "status",
        "reason",
        "budget_seconds",
        "selected_seconds",
        "full_seconds",
        "regression_recall",
        "test_reduction",
        "time_saved_fraction",
        "comparison_valid",
        "planned_files",
        "executed_files",
        "ml_used_fraction",
        "ood_fraction",
    ]
    with (output / "trial-results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for trial in report["trials"]:
            row = {key: trial.get(key) for key in columns}
            row.update(
                {
                    key: trial.get("comparison", {}).get(key)
                    for key in columns
                    if key
                    in {
                        "regression_recall",
                        "test_reduction",
                        "time_saved_fraction",
                        "comparison_valid",
                    }
                }
            )
            # Keep CSV evidence safe when opened in spreadsheet applications.
            writer.writerow(
                {
                    k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                    for k, v in row.items()
                }
            )
    svg = chart_svg(report["summary"])
    (output / "time-saved.svg").write_text(svg, encoding="utf-8")
    (output / "failure-recall.svg").write_text(
        chart_svg(report["summary"], "regression_recall"), encoding="utf-8"
    )
    rows = []
    for method, value in report["summary"].items():
        metrics = value["metrics"]

        def show(field, values=metrics):
            return (
                "Unavailable"
                if values[field]["repository_macro_mean"] is None
                else f"{values[field]['repository_macro_mean']:.1%}"
            )

        rows.append(
            f"| {method} | {value['valid_trials']}/{value['attempted_trials']} | {show('regression_recall')} | {show('time_saved_fraction')} |"
        )
    text = (
        "# ChangeGuard final evaluation\n\n"
        + report["conclusion"]
        + "\n\n| Method | Valid/attempted | Observed failure recall | Time saved |\n|---|---:|---:|---:|\n"
        + "\n".join(rows)
    )
    text += "\n\n## Limitations\n\n" + "\n".join("- " + note for note in report["limitations"])
    text += "\n\n## Reproduction\n\nThe frozen manifest, input hashes, environment snapshot, trial artifacts, and complete exclusions are in final-evaluation.json. Re-run with `python -m changeguard.final_evaluation --manifest MANIFEST --output NEW_DIRECTORY`.\n"
    (output / "FINAL_REPORT.md").write_text(text, encoding="utf-8")
    table = "".join(
        f"<tr><td>{html.escape(r['method'])}</td><td>{html.escape(r['repository_id'])}</td><td>{html.escape(r['status'])}</td><td>{html.escape(r.get('reason') or '')}</td></tr>"
        for r in report["trials"]
    )
    body = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>ChangeGuard final evaluation</title><style>body{{font:15px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#24372b}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;border:1px solid #ddd;text-align:left}}svg{{max-width:100%;height:auto}}pre{{white-space:pre-wrap}}</style><h1>ChangeGuard final evaluation</h1><p>{html.escape(report["conclusion"])}</p>{svg}<h2>Every attempted comparison</h2><table><tr><th>Method</th><th>Repository</th><th>Status</th><th>Exclusion / issue</th></tr>{table}</table><h2>Full report</h2><pre>{html.escape(text)}</pre></html>'
    if report.get("benchmark"):
        benchmark = report["benchmark"]
        metrics = benchmark["metrics"]
        fields = ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "brier_score", "ece"]
        with (output / "benchmark-model-metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({"model": name, **values} for name, values in metrics.items())
        note = (
            f"\n\n## Separate held-out benchmark\n\n{benchmark['fold_count']} repository-held-out folds. This is benchmark-label prediction, separate from the measured runtime study. Source SHA-256: {benchmark['sha256']}.\n\n"
            + "\n".join(
                f"- {name}: F1={values['f1']:.4f}, PR-AUC={values['pr_auc']:.4f}, Brier={values['brier_score']:.4f}, ECE={values['ece']:.4f}"
                for name, values in metrics.items()
            )
        )
        text += note
        (output / "FINAL_REPORT.md").write_text(text, encoding="utf-8")
        body = body.replace("</body>", "") if "</body>" in body else body
        body = body.replace(
            "</html>", f"<h2>Separate held-out benchmark</h2><pre>{html.escape(note)}</pre></html>"
        )
    (output / "final-report.html").write_text(body, encoding="utf-8")


def run_study(manifest_path, output):
    import importlib.util

    if importlib.util.find_spec("matplotlib") is None:
        raise ValueError(
            'Install the reporting extra before running a study: pip install -e ".[evaluation]"'
        )
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "Use a new/empty output directory; existing study evidence is never overwritten"
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "frozen-manifest.json").write_bytes(manifest_path.read_bytes())
    report = {
        "schema_version": 1,
        "manifest_sha256": digest(manifest_path),
        "manifest": manifest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "cases": [],
        "trials": [],
        "limitations": [
            "Observed assertion failures are not proof of newly introduced regressions without a valid base-run comparison.",
            "Timing includes per-file pytest process startup; setup and optional evidence collection are recorded separately.",
            "Repeated runs and seeds are averaged within commits; commits are averaged within repositories. They are not independent repositories.",
            "Intervals resample repository clusters; three repositories remain a small sample.",
            "Unavailable methods and failed trials remain in the report; missing recall is never replaced with zero.",
            "This study does not retrain models on test outcomes or promote a model based on final-test scores.",
        ],
    }
    repetitions = manifest.get("repetitions", 1)
    implementation = [
        Path(__file__),
        Path(__file__).with_name("runner.py"),
        Path(__file__).with_name("selector.py"),
        Path(__file__).with_name("evaluator.py"),
        Path(__file__).with_name("evaluation_provenance.py"),
    ]
    report["implementation_sha256"] = hashlib.sha256(
        b"".join(path.name.encode() + path.read_bytes() for path in sorted(implementation))
    ).hexdigest()
    if manifest.get("benchmark_report"):
        path = manifest_input(manifest_path.parent, manifest["benchmark_report"])
        benchmark = json.loads(path.read_text(encoding="utf-8"))
        folds = benchmark.get("folds", [])
        repos = [fold["held_out_repository"] for fold in folds]
        if (
            len(repos) != len(set(repos))
            or not repos
            or "repository-held-out" not in benchmark.get("evaluation", "")
        ):
            raise ValueError("Expected distinct repository-held-out benchmark folds")
        (output / "benchmark-evaluation.json").write_bytes(path.read_bytes())
        report["benchmark"] = {
            "sha256": digest(path),
            "fold_count": len(folds),
            "repositories": repos,
            "metrics": benchmark["mean_calibrated_metrics_by_model"],
        }
    for case in manifest["cases"]:
        ident = stable_id(f"{case['repository_id']}:{case['commit']}")
        directory = output / ident
        directory.mkdir()
        info = {
            "repository_id": case["repository_id"],
            "commit_sha": case["commit"],
            "case_id": ident,
            "status": "failed",
            "input_sha256": {},
        }
        report["cases"].append(info)
        token = None
        try:
            repo = open_repository(case["repo"]).path
            sha = resolve_commit(repo, case["commit"])
            token = set_active(load_config(repo_path=repo))
            info["target_timestamp"] = subprocess.check_output(
                ["git", "show", "-s", "--format=%cI", sha], cwd=repo, text=True
            ).strip()
            budget = case.get("budget_seconds", 120)
            paths = {
                key: manifest_input(manifest_path.parent, case.get(key))
                for key in ("coverage_path", "outcomes_path", "ml_model", "hybrid_model")
            }
            for key, path in paths.items():
                if path and path.is_file():
                    info["input_sha256"][key] = digest(path)
            coverage = (
                json.loads(paths["coverage_path"].read_text(encoding="utf-8"))
                if paths["coverage_path"]
                else None
            )
            outcomes = (
                json.loads(paths["outcomes_path"].read_text(encoding="utf-8"))
                if paths["outcomes_path"]
                else None
            )
            candidates = build_candidates(repo, sha, {}, [], coverage, outcomes, use_ml=False)
            pools = {
                "dependency_only": candidates,
                "random": candidates,
                "coverage_only": candidates,
                "history_only": candidates,
            }
            missing = {}
            from .selector import _prior_coverage

            accepted_coverage, _, _ = _prior_coverage(repo, sha, coverage)
            if not accepted_coverage or not any(
                c.test_file in accepted_coverage.get("coverage_mappings", {}) for c in candidates
            ):
                missing["coverage_only"] = "No accepted parent-commit coverage observations"
            if not outcomes or not any(c.historical_failure_rate is not None for c in candidates):
                missing["history_only"] = "No prior test-outcome observations"
            for method, key in (("ml_only", "ml_model"), ("hybrid", "hybrid_model")):
                try:
                    models = verified_model(
                        paths[key], case["repository_id"], info["target_timestamp"]
                    )
                    pool = build_candidates(
                        repo,
                        sha,
                        models,
                        [],
                        coverage,
                        outcomes,
                        allow_cold_start=True,
                        model_name=next(iter(models)),
                    )
                    if not pool:
                        raise ValueError("No test candidates exist")
                    if method == "ml_only":
                        pool = pure_ml_pool(repo, sha, paths[key], pool, coverage, outcomes)
                    pools[method] = pool
                except (OSError, ValueError, EOFError, ImportError, TypeError) as exc:
                    missing[method] = str(exc)
            # A case-specific environment is installed once. Each measured run
            # still receives a fresh immutable checkout and Python process.
            install = case.get("install_command", "-m pip install . pytest")
            if " -e " in install:
                raise ValueError(
                    "Final study requires a non-editable installation for environment reuse"
                )
            with execution_workspace(
                repo,
                sha,
                install,
                case.get("setup_timeout", 300),
                Path(case["python_executable"]) if case.get("python_executable") else None,
            ) as (_, python, _, environment):
                info["environment"] = environment
                info["pip_freeze"] = subprocess.check_output(
                    [str(python), "-m", "pip", "freeze"], text=True
                ).splitlines()
                reference_signature = None
                for repetition in range(repetitions):
                    reference_path = directory / f"full-{repetition}.json"
                    with execution_workspace(repo, sha, python_executable=python) as (
                        checkout,
                        interpreter,
                        root,
                        _,
                    ):
                        reference = full_suite(
                            checkout,
                            interpreter,
                            root,
                            case.get("full_timeout", 180),
                            case.get("test_command", "-m pytest"),
                        )
                    write_json(reference_path, reference)
                    signature = {
                        name: value["outcome"] for name, value in reference["outcomes"].items()
                    }
                    if reference_signature is not None and signature != reference_signature:
                        reference["valid_completed_run"] = False
                        info["unstable_full_suite"] = True
                        for prior in report["trials"]:
                            if (
                                prior["repository_id"] == case["repository_id"]
                                and prior["commit_sha"] == sha
                                and prior.get("comparison")
                            ):
                                prior.update(
                                    status="invalid",
                                    reason="Full-suite outcomes differed between repetitions",
                                )
                                prior["comparison"]["comparison_valid"] = False
                    reference_signature = signature
                    reference_comparison = compare_runs(
                        {
                            "outcomes": reference["outcomes"],
                            "wall_time_seconds": reference["wall_time_seconds"],
                        },
                        reference,
                    )
                    report["trials"].append(
                        {
                            "repository_id": case["repository_id"],
                            "commit_sha": sha,
                            "method": "full_suite",
                            "repetition": repetition,
                            "status": "completed"
                            if reference_comparison["comparison_valid"]
                            else "invalid",
                            "comparison": reference_comparison,
                            "full_seconds": reference["wall_time_seconds"],
                            "selected_seconds": reference["wall_time_seconds"],
                            "reference": str(reference_path.relative_to(output)),
                            "reason": "; ".join(reference_comparison["invalid_reasons"])
                            if not reference_comparison["comparison_valid"]
                            else None,
                        }
                    )
                    methods = [
                        (method, seed)
                        for method in METHODS[1:]
                        for seed in (
                            manifest.get("random_seeds", [17, 42, 91])
                            if method == "random"
                            else [42]
                        )
                    ]
                    random.Random(42 + repetition).shuffle(methods)
                    for method, seed in methods:
                        trial = {
                            "repository_id": case["repository_id"],
                            "commit_sha": sha,
                            "method": method,
                            "repetition": repetition,
                            "seed": seed,
                            "budget_seconds": budget,
                            "status": "unavailable",
                            "reason": missing.get(method),
                            "reference": str(reference_path.relative_to(output)),
                        }
                        report["trials"].append(trial)
                        if method in missing:
                            continue
                        if not reference_comparison["comparison_valid"]:
                            trial.update(
                                status="invalid",
                                reason="Full-suite reference failed or did not complete",
                            )
                            continue
                        try:
                            eligible_pool = reference_inventory_pool(pools[method], reference)
                            info["excluded_static_candidates"] = sorted({c.test_file for c in candidates} - {c.test_file for c in reference_inventory_pool(candidates, reference)})
                            if not eligible_pool:
                                trial.update(status="unavailable", reason="Static candidates do not match the configured full-suite inventory")
                                continue
                            strategy = "top_k" if method == "ml_only" else method
                            selection = greedy_knapsack_selection(
                                eligible_pool,
                                budget,
                                strategy=strategy,
                                top_k=max(1, len(candidates)),
                                min_risk=0,
                                seed=seed,
                            )
                            plan = {
                                "commit_sha": sha,
                                "budget_seconds": budget,
                                "selected_tests": [asdict(c) for c in selection.selected_tests],
                            }
                            trial_dir = directory / f"{method}-{repetition}-{seed}"
                            trial_dir.mkdir()
                            write_json(trial_dir / "plan.json", plan)
                            measured = run_execution(
                                repo,
                                sha,
                                plan,
                                trial_dir / "execution.json",
                                python_executable=python,
                                outcomes_path=paths["outcomes_path"],
                                test_command=case.get("test_command", "-m pytest"),
                                preserve_order=True,
                            )
                            comparison = compare_runs(measured["selected_run"], reference)
                            trial.update(
                                status="completed" if comparison["comparison_valid"] else "invalid",
                                comparison=comparison,
                                reason="; ".join(comparison["invalid_reasons"])
                                if not comparison["comparison_valid"]
                                else None,
                                selected_seconds=measured["selected_run"]["wall_time_seconds"],
                                full_seconds=reference["wall_time_seconds"],
                                artifact=str((trial_dir / "execution.json").relative_to(output)),
                                artifact_sha256=digest(trial_dir / "execution.json"),
                                stop_reason=measured["selected_run"]["stop_reason"],
                                planned_files=len(plan["selected_tests"]),
                                executed_files=len(measured["selected_run"]["executions"]),
                                ml_used_fraction=sum(
                                    c.failure_probability is not None for c in eligible_pool
                                )
                                / len(eligible_pool),
                                ood_fraction=sum(bool(c.is_ood) for c in eligible_pool)
                                / len(eligible_pool),
                                reference_sha256=digest(reference_path),
                                scoring_modes=sorted({c.scoring_mode for c in pools[method]}),
                            )
                        except (
                            OSError,
                            ValueError,
                            RuntimeError,
                            subprocess.SubprocessError,
                        ) as exc:
                            trial.update(status="failed", reason=str(exc))
                        write_json(output / "progress.json", report)
            info["status"] = "completed"
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            info["error"] = str(exc)
            represented = {
                (t["method"], t.get("repetition"), t.get("seed"))
                for t in report["trials"]
                if t["repository_id"] == case["repository_id"] and t["commit_sha"] == case["commit"]
            }
            planned = [
                (method, repetition, seed)
                for repetition in range(repetitions)
                for method in METHODS
                for seed in (
                    [None]
                    if method == "full_suite"
                    else manifest.get("random_seeds", [17, 42, 91])
                    if method == "random"
                    else [42]
                )
            ]
            for method, repetition, seed in planned:
                if (method, repetition, seed) not in represented:
                    report["trials"].append(
                        {
                            "repository_id": case["repository_id"],
                            "commit_sha": case["commit"],
                            "method": method,
                            "repetition": repetition,
                            "seed": seed,
                            "status": "failed",
                            "reason": str(exc),
                        }
                    )
        finally:
            if token is not None:
                reset_active(token)
        print(f"Final evaluation: {case['repository_id']} · {info['status']}", flush=True)
    report["summary"] = independent_summary(report["trials"])
    actual = [
        r
        for r in report["trials"]
        if r["method"] == "full_suite" and r.get("comparison", {}).get("comparison_valid")
    ]
    report["readiness"] = {
        "valid_repositories": len({r["repository_id"] for r in actual}),
        "fault_observations": sum(
            (r["comparison"].get("full_failing_test_count") or 0) for r in actual
        ),
        "all_methods_available": all(
            data["valid_trials"] > 0 for data in report["summary"].values()
        ),
    }
    supported = [
        {
            (row["repository_id"], row["commit_sha"])
            for row in report["trials"]
            if row["method"] == method and row.get("comparison", {}).get("comparison_valid")
        }
        for method in METHODS
    ]
    matched = set.intersection(*supported)
    report["matched_case_summary"] = independent_summary(
        [row for row in report["trials"] if (row["repository_id"], row["commit_sha"]) in matched]
    )
    report["readiness"]["matched_cases_all_methods"] = len(matched)
    registered_cases = {(case["repository_id"], case["commit"]) for case in manifest["cases"]}
    report["readiness"]["all_methods_available"] = bool(registered_cases) and matched == registered_cases
    report["readiness"]["faulty_cases"] = len(
        {
            (row["repository_id"], row["commit_sha"])
            for row in actual
            if row["comparison"].get("full_failing_test_count", 0) > 0
        }
    )
    report["limitations"].append(
        "Main tables include method-specific available cases. Use matched_case_summary for comparisons on identical case sets; unavailable methods must not be interpreted as losing to available ones."
    )
    report["limitations"].append(
        "Runtime method order is seeded/shuffled. Adaptive duration estimates are enabled while each method's plan order is preserved, including random selection."
    )
    report["limitations"].append(
        "Optional GNN is not evaluated without a validated trained artifact and independent provenance."
    )
    report["limitations"].append(
        "ML-only is an explicitly unguarded research baseline; hybrid retains production fallback/abstention. ml_used_fraction and ood_fraction expose the actual behaviour. Research bypass is never enabled in the UI or normal recommendations."
    )
    report["limitations"].append("Candidate inventory is restricted to test-file identities observed in the configured full-suite reference, excluding helpers and deselected/opt-in files. Reference labels and durations are not selection features.")
    report["conclusion"] = (
        "Preliminary runtime study. Failure-detection performance is not established."
        if not report["readiness"]["fault_observations"]
        else "Observed failure-detection study; inspect exclusions, sample size and paired-run validity before drawing conclusions."
    )
    report["study_status"] = "complete" if report["readiness"]["all_methods_available"] else "partial"
    if report["study_status"] == "partial":
        report["conclusion"] = "Partial evaluation: some registered cases or methods are unavailable/invalid. " + report["conclusion"]
    if all(case.get("evidence_kind") == "synthetic_fixture" for case in manifest["cases"]):
        report["conclusion"] = (
            "Synthetic integration demonstration only; these results are not real-repository performance evidence."
        )
    export_report(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument(
        "--render-existing",
        type=Path,
        help="Re-export an existing study without executing repository tests",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.render_existing:
        args.output.mkdir(parents=True, exist_ok=True)
        report = json.loads(args.render_existing.read_text(encoding="utf-8"))
        export_report(args.output, report)
        return 0
    else:
        report = run_study(args.manifest, args.output)
        return (
            0
            if all(case["status"] == "completed" for case in report["cases"])
            and report["readiness"]["valid_repositories"]
            else 2
        )


if __name__ == "__main__":
    raise SystemExit(main())
