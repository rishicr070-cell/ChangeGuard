"""Temporal calibration, independent evaluation, and deployable calibrated bundles."""
import json
from dataclasses import asdict

import joblib
import numpy as np
from sklearn.metrics import f1_score

from .calibration import (
    bootstrap_confidence_intervals,
    calibrate_model,
    evaluate_model_comprehensive,
    run_ablation_study,
)
from .evaluation_provenance import linked_groups, timestamp, training_provenance


def task_groups(rows):
    return [f"{r.get('repository_id', 'local')}:{r.get('task_id') or r.get('commit_sha') or 'synthetic-'+str(i)}" for i, r in enumerate(rows)]


def partition_groups(rows):
    """Tasks sharing the same base commit cannot cross fitting boundaries."""
    return [f"{r.get('repository_id', 'local')}:{r.get('commit_sha') or r.get('task_id') or 'synthetic-'+str(i)}" for i, r in enumerate(rows)]


def temporal_partition(rows):
    ordered = sorted(rows, key=lambda r: timestamp(r["committed_at"]) if r.get("committed_at") else timestamp("1970-01-01"))
    groups = linked_groups(ordered)
    keys = list(dict.fromkeys(groups))
    if len(keys) < 2:
        raise ValueError("At least two tasks are required for temporal calibration")
    later = set(keys[max(1, int(len(keys)*.8)):])
    pairs = list(zip(ordered, groups, strict=True))
    training, validation = [r for r, k in pairs if k not in later], [r for r, k in pairs if k in later]
    if all(r.get("committed_at") for r in ordered):
        boundary = min(timestamp(r["committed_at"]) for r in validation)
        overlapping = {k for r, k in pairs if k not in later and timestamp(r["committed_at"]) >= boundary}
        training = [r for r, k in pairs if k not in later and k not in overlapping]
    return training, validation


def observed_durations(rows):
    from .model import _number
    values = np.array([_number(r.get("expected_test_duration_seconds")) for r in rows])
    return values if np.isfinite(values).all() and (values > 0).all() else None


def check_partitions(training, validation, test):
    from .model import _labels
    if any(not part or len(np.unique(_labels(part))) < 2 for part in (training, validation)) or not test:
        raise ValueError("Training/calibration require both labels, and test rows must exist")
    # Synthetic unit fixtures may omit commit metadata. Real inputs must keep
    # entire tasks separate and their timestamps ordered across the boundary.
    if all(r.get("commit_sha") for part in (training, validation, test) for r in part):
        groups = linked_groups(training + validation + test)
        sets = [set(groups[:len(training)]), set(groups[len(training):len(training)+len(validation)]), set(groups[len(training)+len(validation):])]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)):
            raise ValueError("Task/commit overlap across train, calibration, and test")
    if all(r.get("committed_at") for part in (training, validation, test) for r in part):
        if max(timestamp(r["committed_at"]) for r in training) >= min(timestamp(r["committed_at"]) for r in validation):
            raise ValueError("Training and calibration dates overlap")
        if {r.get("repository_id") for r in test} & {r.get("repository_id") for r in training + validation} and max(timestamp(r["committed_at"]) for r in validation) >= min(timestamp(r["committed_at"]) for r in test):
            raise ValueError("Calibration and temporal test dates overlap")


def _metrics(pipeline, rows, threshold):
    from .model import _labels, _matrix
    result = asdict(evaluate_model_comprehensive(pipeline, _matrix(rows), _labels(rows),
        observed_durations(rows), groups=task_groups(rows), rows=rows, threshold=threshold))
    result["evaluation_scope"] = "independent_held_out_test"
    groups = task_groups(rows)
    if len(set(groups)) >= 2:
        result["f1_cluster_bootstrap_95pct"] = bootstrap_confidence_intervals(
            pipeline, _matrix(rows), _labels(rows),
            lambda y, pred, prob: f1_score(y, pred, zero_division=0),
            groups=groups, threshold=threshold, n_bootstrap=200)
    else:
        result["f1_cluster_bootstrap_95pct"] = None
    return result


def fit_bundle(template, training, validation, method):
    from .model import _fit, _labels, _matrix
    pipeline = _fit(template, _matrix(training), _labels(training))
    return calibrate_fitted(pipeline, training, validation, method)


class HybridProbabilityModel:
    """A fixed evidence mixture; calibration is applied to the whole mixture."""
    def __init__(self, model, training, history_weight=.1):
        from .model import FEATURE_COLUMNS
        self.model = model
        self.columns = FEATURE_COLUMNS
        if not 0 <= history_weight <= .8:
            raise ValueError("Hybrid history weight must be between 0 and .8")
        self.history_weight = history_weight
        self.model_weight = .8 - history_weight
        self.history_scale = max(1., float(self._history(training).max()))

    def _history(self, X):
        return np.log1p(np.maximum(0, X[:, self.columns.index("historical_cochange_frequency")])) + np.maximum(0, X[:, self.columns.index("recent_failure_rate")])

    def predict_proba(self, X):
        direct = X[:, self.columns.index("test_is_direct_candidate")] > 0
        indirect = X[:, self.columns.index("test_is_indirect_candidate")] > 0
        distance = np.maximum(1, X[:, self.columns.index("dependency_distance")])
        dependency = np.where(direct, 1., np.where(indirect, 1/(1+distance), 0.))
        scores = getattr(self, "model_weight", .7)*self.model.predict_proba(X)[:, 1] + .2*dependency + getattr(self, "history_weight", .1)*np.clip(self._history(X)/self.history_scale, 0, 1)
        return np.column_stack([1-scores, scores])


def calibrate_fitted(pipeline, training, validation, method):
    from .model import FEATURE_COLUMNS, _best_f1_threshold, _labels, _matrix
    from .uncertainty import DistributionGuard
    calibrated, diagnostics = calibrate_model(pipeline, _matrix(validation), _labels(validation), method=method)
    threshold = _best_f1_threshold(_labels(validation), calibrated.predict_proba(_matrix(validation))[:, 1])
    guard = DistributionGuard().fit(_matrix(training))
    return {"pipeline": calibrated, "features": FEATURE_COLUMNS, "threshold": threshold,
        "evaluation_provenance": training_provenance(training, validation),
        "calibration": {"method": method, "fit_diagnostics": asdict(diagnostics)},
        "distribution_guard": guard, "training_provenance": "temporal train/calibration; base estimator not refitted on calibration rows",
        "train_task_count": len(set(task_groups(training))),
        "calibration_task_count": len(set(task_groups(validation)))}, diagnostics, pipeline


def train(dataset_path, models_dir, reports_dir, method="isotonic", cv=None):
    from .deployment import protect_active_directory
    protect_active_directory(models_dir)
    from .model import _labelled, _labels, _matrix, _pipelines, load_dataset
    if cv is not None:
        raise ValueError("--cv is unsupported; use the dedicated temporal calibration split")
    rows = _labelled(load_dataset(dataset_path))
    if rows and {row.get("split_strategy") for row in rows} == {"repository_disjoint"}:
        from .scope_training import train as train_scope
        return train_scope(dataset_path, reports_dir=reports_dir, models_dir=models_dir, method=method)
    training = [r for r in rows if r.get("split") == "train"]
    validation = [r for r in rows if r.get("split") == "validation"]
    test = [r for r in rows if r.get("split") == "test"]
    check_partitions(training, validation, test)
    models_dir.mkdir(parents=True, exist_ok=True)
    result = {"models": {}, "calibration": {}, "comprehensive_metrics": {}, "uncalibrated_metrics": {},
        "ablations": {}, "confidence_intervals": {}, "dataset": str(dataset_path),
        "row_counts": {"train": len(training), "validation": len(validation), "test": len(test)},
        "limitations": ["Calibration fitting diagnostics are not independent quality measurements.",
                        "Reliability describes observed frequencies, not correctness confidence for an individual test."]}
    result["temporal_metadata_verified"] = all(r.get("commit_sha") and r.get("committed_at") for r in rows)
    if not result["temporal_metadata_verified"]:
        result["limitations"].append("Commit/date metadata missing: supplied split labels were used, but chronology cannot be independently verified.")
    for name, template in _pipelines().items():
        bundle, diagnostics, raw = fit_bundle(template, training, validation, method)
        metrics = _metrics(bundle["pipeline"], test, bundle["threshold"])
        bundle["calibration"]["independent_test_metrics"] = metrics
        path = models_dir / f"{name}_calibrated.joblib"
        joblib.dump(bundle, path)
        result["models"][name] = {"artifact": str(path), "threshold_from_validation": bundle["threshold"]}
        result["calibration"][name] = {"method": method, "fit_diagnostics": asdict(diagnostics), "independent_test": metrics}
        result["comprehensive_metrics"][name] = metrics
        result["confidence_intervals"][name] = metrics["f1_cluster_bootstrap_95pct"]
        result["uncalibrated_metrics"][name] = _metrics(raw, test, .5)
        ablations = run_ablation_study(template, _matrix(training), _labels(training),
            _matrix(validation), _labels(validation), _matrix(test), _labels(test), bundle["features"],
            calibration_method=method, groups=task_groups(test), rows=test, test_durations=observed_durations(test))
        result["ablations"][name] = {k: asdict(v) for k, v in ablations.items()}
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "calibrated-evaluation.json"
    result["report_path"] = str(path)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def cross_project(dataset_path, reports_dir, models_dir=None, method="isotonic"):
    if models_dir is not None:
        from .deployment import protect_active_directory
        protect_active_directory(models_dir)
    from .model import (
        _dependency_scores,
        _history_scores,
        _labelled,
        _labels,
        _matrix,
        _pipelines,
        _score_metrics,
        load_dataset,
    )
    rows = _labelled(load_dataset(dataset_path))
    if rows and {row.get("split_strategy") for row in rows} == {"repository_disjoint"}:
        from .scope_training import train as train_scope
        return train_scope(dataset_path, reports_dir=reports_dir, models_dir=models_dir, export=models_dir is not None, method=method)
    if any(not r.get("repository_id") or not r.get("commit_sha") or not r.get("committed_at") for r in rows):
        raise ValueError("Cross-project calibration requires repository, commit and timestamp metadata on every row")
    repositories = sorted({r.get("repository_id") for r in rows if r.get("repository_id")})
    if len(repositories) < 3:
        raise ValueError("At least three repositories are required for held-out evaluation and calibration")
    result = {"dataset": str(dataset_path), "folds": [], "skipped_folds": [], "repository_count": len(repositories),
        "task_count": len(set(task_groups(rows))), "evaluation": "repository-held-out; chronological task-grouped calibration",
        "limitations": ["Time-budget metrics unavailable unless all observed durations are valid.",
                        "Final base estimators use the earlier 80% of tasks; later 20% calibrate them without refitting."]}
    for held_out in repositories:
        training, validation = temporal_partition([r for r in rows if r["repository_id"] != held_out])
        test = [r for r in rows if r["repository_id"] == held_out]
        try:
            check_partitions(training, validation, test)
        except ValueError as exc:
            result["skipped_folds"].append({"repository": held_out, "reason": str(exc)})
            continue
        fold = {"held_out_repository": held_out, "metrics": {}, "calibrated_metrics": {}, "calibration_diagnostics": {}}
        raw_models = {}
        for name, template in _pipelines().items():
            bundle, diagnostics, raw = fit_bundle(template, training, validation, method)
            raw_models[name] = raw
            fold["metrics"][name] = _metrics(raw, test, .5)
            fold["calibrated_metrics"][name] = _metrics(bundle["pipeline"], test, bundle["threshold"])
            assessment = bundle["distribution_guard"].assess(_matrix(test))
            fold["calibrated_metrics"][name]["ood_fraction"] = float(np.mean(assessment["is_ood"]))
            fold["calibration_diagnostics"][name] = {"fit": asdict(diagnostics), "threshold_from_validation": bundle["threshold"]}
        hybrid = HybridProbabilityModel(raw_models["gradient_boosting"], _matrix(training))
        hybrid_bundle, diagnostics, _ = calibrate_fitted(hybrid, training, validation, method)
        fold["metrics"]["changeguard_hybrid"] = _metrics(hybrid, test, .5)
        fold["calibrated_metrics"]["changeguard_hybrid_calibrated"] = _metrics(hybrid_bundle["pipeline"], test, hybrid_bundle["threshold"])
        fold["calibration_diagnostics"]["changeguard_hybrid_calibrated"] = {"fit": asdict(diagnostics), "threshold_from_validation": hybrid_bundle["threshold"]}
        for name, scores in (("dependency_only", _dependency_scores(test)), ("history_only", _history_scores(test))):
            fold["metrics"][name] = _score_metrics(_labels(test), scores)
        result["folds"].append(fold)
        print(f"[calibrated] evaluated {held_out}", flush=True)
    if not result["folds"]:
        raise ValueError("No valid evaluation folds; inspect class balance and chronological groups")
    result["evaluated_fold_count"] = len(result["folds"])
    for field, output in (("metrics", "mean_metrics_by_model"), ("calibrated_metrics", "mean_calibrated_metrics_by_model")):
        result[output] = {}
        for name in result["folds"][0][field]:
            result[output][name] = {}
            for metric in ("precision", "recall", "f1", "pr_auc", "roc_auc", "brier_score", "ece"):
                values = [f[field][name].get(metric) for f in result["folds"] if name in f[field]]
                values = [v for v in values if v is not None]
                if values:
                    result[output][name][metric] = float(np.mean(values))
    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        training, validation = temporal_partition(rows)
        result["calibrated_artifacts"] = {}
        for name, template in _pipelines().items():
            bundle, _, raw = fit_bundle(template, training, validation, method)
            bundle["calibration"]["independent_evaluation_report"] = str(reports_dir / "cross-project-calibrated.json")
            path = models_dir / f"{name}_calibrated.joblib"
            joblib.dump(bundle, path)
            result["calibrated_artifacts"][name] = str(path)
            if name == "gradient_boosting":
                hybrid_bundle, _, _ = calibrate_fitted(HybridProbabilityModel(raw, _matrix(training)), training, validation, method)
                hybrid_bundle["calibration"]["independent_evaluation_report"] = str(reports_dir / "cross-project-calibrated.json")
                hybrid_path = models_dir / "changeguard_hybrid_calibrated.joblib"
                joblib.dump(hybrid_bundle, hybrid_path)
                result["calibrated_artifacts"]["changeguard_hybrid_calibrated"] = str(hybrid_path)
    result["repository_cluster_confidence_intervals"] = {}
    rng = np.random.default_rng(42)
    for name in result["mean_calibrated_metrics_by_model"]:
        result["repository_cluster_confidence_intervals"][name] = {}
        for metric in ("f1", "brier_score", "ece"):
            values = np.array([fold["calibrated_metrics"][name][metric] for fold in result["folds"]])
            draws = rng.choice(values, size=(500, len(values)), replace=True).mean(axis=1)
            result["repository_cluster_confidence_intervals"][name][metric] = np.quantile(draws, [.025, .975]).tolist() if len(values) > 1 else None
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / "cross-project-calibrated.json"
    result["report_path"] = str(path)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
