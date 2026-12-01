"""Repository-disjoint evaluation and deployment for expanded training scope.

Mutation task dates are unavailable: these are repository-held-out experiments,
not chronological studies. Deployment fitting never overwrites frozen metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from .calibrated_training import HybridProbabilityModel, calibrate_fitted, task_groups
from .calibration import evaluate_model_comprehensive
from .config import MODELS_DIR, REPORTS_DIR
from .model import (
    FEATURE_COLUMNS,
    _best_f1_threshold,
    _dependency_scores,
    _labels,
    _matrix,
    _pipelines,
    _score_metrics,
    load_dataset,
)

SHARED_FEATURES = ("changed_source_file_count", "test_imports_changed_file", "test_is_direct_candidate", "test_is_indirect_candidate", "dependency_distance")


def shared_signal_rows(rows):
    """Do not let feature availability identify the label's data source."""
    return [{**row, **{column: "" for column in FEATURE_COLUMNS if column not in SHARED_FEATURES}} for row in rows]


def ordered_repositories(rows):
    return sorted({row["repository_id"] for row in rows}, key=lambda value: hashlib.sha256(("scope-split-42:" + value).encode()).hexdigest())


def repository_partitions(rows, test_repositories, calibration_count):
    test_set = set(test_repositories)
    repositories = set(ordered_repositories(rows))
    if len(test_set) != len(test_repositories) or not test_set <= repositories:
        raise ValueError("Unknown or duplicate held-out repositories")
    if type(calibration_count) is not int or not 1 <= calibration_count < len(repositories - test_set):
        raise ValueError("Calibration count must leave repositories for base fitting")
    remaining = [name for name in ordered_repositories(rows) if name not in test_set]
    calibration = set(remaining[:calibration_count])
    training = set(remaining[calibration_count:])
    if training & calibration or training & test_set or calibration & test_set:
        raise ValueError("Repository split leakage")
    parts = [[row for row in rows if row["repository_id"] in group] for group in (training, calibration, test_set)]
    for part in parts[:2]:
        if not part or len(set(_labels(part))) != 2:
            raise ValueError("Fitting and calibration each require both observed classes")
    return parts


def balanced_weights(rows):
    tasks = defaultdict(set)
    labels = defaultdict(set)
    counts = Counter()
    for row in rows:
        repo, task, label = row["repository_id"], row["task_id"], int(row["label_test_failed"])
        tasks[repo].add(task)
        labels[(repo, task)].add(label)
        counts[(repo, task, label)] += 1
    weights = np.array([1 / (len(tasks[row["repository_id"]]) * len(labels[(row["repository_id"], row["task_id"])]) * counts[(row["repository_id"], row["task_id"], int(row["label_test_failed"]))]) for row in rows])
    return weights / weights.mean()


def fit_models(training, calibration, method="platt"):
    x, y = _matrix(training), _labels(training)
    fitted, bundles = {}, {}
    weights = balanced_weights(training)
    for name, template in _pipelines().items():
        pipeline = clone(template)
        if "class_weight" in pipeline.named_steps["model"].get_params():
            pipeline.set_params(model__class_weight=None)
        pipeline.fit(x, y, model__sample_weight=weights)
        fitted[name] = pipeline
        bundle, _, _ = calibrate_fitted(pipeline, training, calibration, method)
        bundles[name + "_calibrated"] = bundle
    hybrid = HybridProbabilityModel(fitted["gradient_boosting"], _matrix(training), history_weight=0)
    bundles["changeguard_hybrid_calibrated"], _, _ = calibrate_fitted(hybrid, training, calibration, method)
    for bundle in bundles.values():
        bundle["training_provenance"] = f"repository-disjoint fitting and {method} calibration; synthetic mutation timestamps unavailable"
        bundle["split_strategy"] = "repository_disjoint"
        bundle["weighting"] = "equal repository, equal task within repository, balanced observed classes within task"
        bundle["training_repositories"] = sorted({row["repository_id"] for row in training})
        bundle["calibration_repositories"] = sorted({row["repository_id"] for row in calibration})
    return fitted, bundles


def metrics(bundle, rows):
    return asdict(evaluate_model_comprehensive(bundle["pipeline"], _matrix(rows), _labels(rows),
        groups=task_groups(rows), rows=rows, threshold=bundle["threshold"]))


def train(dataset, folds=5, reports_dir=None, models_dir=None, export=True, method="platt"):
    from .deployment import active_model_deployment, protect_active_directory
    if type(folds) is not int or folds < 3:
        raise ValueError("At least three repository-held-out folds are required")
    if method not in {"platt", "isotonic"}:
        raise ValueError("Unknown calibration method")
    dataset = Path(dataset).resolve()
    rows = shared_signal_rows(load_dataset(dataset))
    repos = ordered_repositories(rows)
    if len(repos) < 50:
        raise ValueError("Expanded deployment requires at least 50 contributing repositories")
    if folds > len(repos):
        raise ValueError("Fold count cannot exceed the number of repositories")
    summary = json.loads(dataset.with_suffix(".summary.json").read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if summary.get("dataset_sha256") != source_hash or summary.get("row_count") != len(rows) or summary.get("repository_count") != len(repos):
        raise ValueError("Dataset content/counts differ from its provenance summary")
    identities = [(row["repository_id"], row["task_id"], row["test_file"]) for row in rows]
    if len(set(identities)) != len(rows) or any(not all(identity) for identity in identities):
        raise ValueError("Duplicate or incomplete file-level training identities")
    if any(str(row.get("label_test_failed")) not in {"0", "1"} or str(row.get("label_available")) != "1" for row in rows):
        raise ValueError("Training requires observed binary labels")
    output = (Path(reports_dir) if reports_dir else REPORTS_DIR / f"scope-{len(repos)}").resolve()
    deployment = active_model_deployment()
    if deployment and output == Path(deployment["evaluation_report"]).parent:
        raise ValueError("Evaluation cannot overwrite active deployment evidence; choose a new report directory")
    calibrated_dir = (Path(models_dir) if models_dir else MODELS_DIR / f"scope-{len(repos)}" / "calibrated").resolve()
    if export:
        protect_active_directory(calibrated_dir)
        if any(calibrated_dir.glob("*.joblib")) or any((calibrated_dir.parent / "baselines").glob("*.joblib")):
            raise ValueError("Export requires a fresh candidate model directory")
    for row in rows:
        for column in SHARED_FEATURES:
            value = row.get(column)
            if value not in (None, "") and not np.isfinite(float(value)):
                raise ValueError("Training features must contain finite numeric values")
    output.mkdir(parents=True, exist_ok=True)
    protocol_bytes = Path(__file__).read_bytes()
    protocol_sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ("scope_training.py", "calibrated_training.py", "model.py", "calibration.py")}
    protocol_hash = hashlib.sha256(json.dumps(protocol_sources, sort_keys=True).encode()).hexdigest()
    # Validate all cached evidence before replacing any frozen protocol snapshot.
    for cache in output.glob("fold-*.json"):
        record = json.loads(cache.read_text(encoding="utf-8"))
        if record.get("dataset_sha256") != source_hash or record.get("protocol_sha256") != protocol_hash or record.get("fold_count") != folds:
            raise ValueError("Existing folds use a different training protocol; use a separate output directory")
    (output / "training-protocol.py").write_bytes(protocol_bytes)
    receipt = {"dataset": str(dataset), "dataset_sha256": source_hash, "repository_count": len(repos), "row_count": len(rows),
        "evaluation": "repository-disjoint fitting, calibration and test; no temporal claim", "folds": [],
        "features_used": SHARED_FEATURES,
        "protocol_sources": protocol_sources,
        "limitations": summary["limitations"] + ["File-level labels differ from the older case-level benchmark; scores are not directly comparable.", "No runtime savings are inferred from imported labels."]}
    repo_scores = defaultdict(list)
    for fold in range(folds):
        cache = output / f"fold-{method}-{fold}.json"
        if cache.exists():
            record = json.loads(cache.read_text(encoding="utf-8"))
            if record.get("dataset_sha256") != source_hash or record.get("protocol_sha256") != protocol_hash or record.get("fold_count") != folds:
                raise ValueError("Existing fold uses a different dataset; use a separate output directory")
        else:
            held_out = repos[fold::folds]
            training, calibration, test = repository_partitions(rows, held_out, max(5, int(len(repos)*.15)))
            fitted, bundles = fit_models(training, calibration, method)
            record = {"fold": fold, "fold_count": folds, "protocol_sha256": protocol_hash, "dataset_sha256": source_hash, "test_repositories": held_out,
                "training_repositories": sorted({row["repository_id"] for row in training}),
                "calibration_repositories": sorted({row["repository_id"] for row in calibration}),
                "calibrated_metrics": {}, "uncalibrated_metrics": {}, "per_repository": {}, "baseline": {}}
            for name, bundle in bundles.items():
                record["calibrated_metrics"][name] = metrics(bundle, test)
                record["per_repository"][name] = {repo: metrics(bundle, [row for row in test if row["repository_id"] == repo]) for repo in held_out}
            for name, pipeline in fitted.items():
                threshold = _best_f1_threshold(_labels(calibration), pipeline.predict_proba(_matrix(calibration))[:, 1])
                record["uncalibrated_metrics"][name] = _score_metrics(_labels(test), pipeline.predict_proba(_matrix(test))[:, 1], threshold)
            threshold = _best_f1_threshold(_labels(calibration), _dependency_scores(calibration))
            record["baseline"]["dependency_only"] = _score_metrics(_labels(test), _dependency_scores(test), threshold)
            record["baseline_per_repository"] = {repo: _score_metrics(_labels([row for row in test if row["repository_id"] == repo]), _dependency_scores([row for row in test if row["repository_id"] == repo]), threshold) for repo in held_out}
            cache.write_text(json.dumps(record, indent=2), encoding="utf-8")
        receipt["folds"].append(record)
        for name, per_repo in record["per_repository"].items():
            repo_scores[name].extend(per_repo.values())
        print(f"Evaluated fold {fold+1}/{folds}: {len(record['test_repositories'])} held-out repositories", flush=True)
    receipt["evaluated_fold_count"] = folds
    if {repo for fold in receipt["folds"] for repo in fold["test_repositories"]} != set(repos):
        raise ValueError("Held-out evaluation did not cover every repository")
    baseline_metrics = [metrics for fold in receipt["folds"] for metrics in fold["baseline_per_repository"].values()]
    receipt["mean_dependency_baseline_metrics"] = {metric: float(np.mean([row[metric] for row in baseline_metrics if row.get(metric) is not None])) for metric in ("f1", "precision", "recall", "pr_auc", "roc_auc")}
    receipt["report_path"] = str(output / "cross-project-calibrated.json")
    receipt["mean_calibrated_metrics_by_model"] = {name: {metric: float(np.mean([row[metric] for row in values if row.get(metric) is not None])) for metric in ("f1", "precision", "recall", "pr_auc", "roc_auc", "brier_score", "ece")} for name, values in repo_scores.items()}
    rng = np.random.default_rng(42)
    receipt["repository_bootstrap_f1_95pct"] = {name: np.quantile([np.mean(rng.choice([row["f1"] for row in values], len(values), replace=True)) for _ in range(1000)], [.025, .975]).tolist() for name, values in repo_scores.items()}
    (output / "cross-project-calibrated.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (output / "calibrated-evaluation.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if not export:
        return receipt
    # Frozen held-out metrics above remain untouched. Export separate final
    # bundles using every repository for either base fitting or calibration.
    training, calibration, _ = repository_partitions(rows, [], max(5, int(len(repos)*.2)))
    fitted, bundles = fit_models(training, calibration, method)
    calibrated_dir = (Path(models_dir) if models_dir else MODELS_DIR / f"scope-{len(repos)}" / "calibrated").resolve()
    protect_active_directory(calibrated_dir)
    destination = calibrated_dir.parent
    baseline_dir = destination / "baselines"
    calibrated_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    for name, bundle in bundles.items():
        bundle.update(dataset_sha256=source_hash, dataset_summary=summary, training_scope_repositories=len(repos), evaluation_report=str(output / "cross-project-calibrated.json"), features_used=list(SHARED_FEATURES))
        path = calibrated_dir / f"{name}.joblib"
        joblib.dump(bundle, path)
        restored = joblib.load(path)
        probabilities = restored["pipeline"].predict_proba(_matrix(rows[:20]))
        if probabilities.shape != (min(20, len(rows)), 2) or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError(f"Export smoke check failed: {name}")
    for name, pipeline in fitted.items():
        path = baseline_dir / f"{name}.joblib"
        joblib.dump({"pipeline": pipeline, "features": FEATURE_COLUMNS, "dataset_sha256": source_hash,
                     "training_repositories": sorted({row['repository_id'] for row in training}), "dataset_summary": summary}, path)
        probabilities = joblib.load(path)["pipeline"].predict_proba(_matrix(rows[:20]))
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any() or not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError(f"Baseline export smoke check failed: {name}")
    deployment = {"model_dir": str(calibrated_dir), "dataset": str(dataset), "summary": summary, "report_path": receipt["report_path"],
        "features_used": list(SHARED_FEATURES),
        "evaluation_report": str(output / "cross-project-calibrated.json"), "calibrated_models": sorted(bundles),
        "baseline_models": sorted(fitted), "base_fit_repositories": len({row['repository_id'] for row in training}),
        "calibration_repositories": len({row['repository_id'] for row in calibration}), "chronology_verified": False}
    (destination / "deployment.json").write_text(json.dumps(deployment, indent=2), encoding="utf-8")
    print(json.dumps({"deployed_scope": len(repos), "model_dir": str(calibrated_dir), "metrics": receipt["mean_calibrated_metrics_by_model"]}, indent=2), flush=True)
    return {**receipt, **deployment}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    train(args.dataset, args.folds, reports_dir=args.report_dir, models_dir=args.model_dir)
