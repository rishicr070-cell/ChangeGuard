"""Validated, explainable test-file selection under an estimated time budget."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Any

STRATEGIES = ("hybrid", "risk_aware", "top_k", "random", "dependency_only", "coverage_only", "history_only")


@dataclass(frozen=True)
class TestCandidate:
    test_file: str
    risk_score: float
    estimated_duration: float
    dependency_distance: int
    is_direct_candidate: bool
    is_indirect_candidate: bool
    coverage_fraction: float
    historical_failure_rate: float | None
    cochange_frequency: int
    explanation_parts: list[str]
    duration_source: str = "supplied"
    scoring_mode: str = "dependency_fallback"
    warnings: tuple[str, ...] = ()
    failure_probability: float | None = None
    is_calibrated: bool = False
    low_history: bool = True
    is_ood: bool | None = None
    distribution_score: float | None = None
    model_threshold: float | None = None
    calibration_summary: dict = field(default_factory=dict)
    estimated_process_overhead_seconds: float = 0.0

    __test__ = False


@dataclass(frozen=True)
class SelectionResult:
    selected_tests: list[TestCandidate]
    total_estimated_time: float
    budget_seconds: float
    regression_recall_estimate: float | None
    precision_estimate: float | None
    unselected_count: int
    selection_method: str
    scoring_mode: str = "dependency_fallback"
    selected_score_share: float = 0.0
    mean_selected_score: float = 0.0
    warnings: list[str] = field(default_factory=list)
    explanations: list[dict] = field(default_factory=list)


def _finite(value: Any, name: str, low: float = 0, high: float = math.inf) -> float:
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be finite and between {low} and {high}.")
    return number


def greedy_knapsack_selection(candidates, budget_seconds, risk_weight=1.0,
        coverage_weight=.5, diversity_weight=.2, scoring_mode="dependency_fallback",
        strategy="hybrid", top_k=10, min_risk=.05, seed=42):
    budget = _finite(budget_seconds, "budget_seconds")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    _finite(min_risk, "min_risk", 0, 1)
    for name, weight in (("risk_weight", risk_weight), ("coverage_weight", coverage_weight), ("diversity_weight", diversity_weight)):
        _finite(weight, name)
    unique = {}
    for candidate in candidates:
        _finite(candidate.risk_score, "risk_score", 0, 1)
        _finite(candidate.coverage_fraction, "coverage_fraction", 0, 1)
        if _finite(candidate.estimated_duration, "estimated_duration") <= 0:
            raise ValueError("estimated_duration must be positive")
        if candidate.historical_failure_rate is not None:
            _finite(candidate.historical_failure_rate, "historical_failure_rate", 0, 1)
        if candidate.test_file in unique and unique[candidate.test_file] != candidate:
            raise ValueError(f"Conflicting duplicate candidate: {candidate.test_file}")
        unique[candidate.test_file] = candidate
    pool = sorted(unique.values(), key=lambda c: c.test_file)
    def value(c):
        dependency = 1.0 if c.is_direct_candidate else (1 / (1 + c.dependency_distance) if c.is_indirect_candidate and c.dependency_distance > 0 else 0.0)
        history = c.historical_failure_rate or 0.0
        if strategy == "dependency_only":
            return dependency
        if strategy == "coverage_only":
            return c.coverage_fraction
        if strategy == "history_only":
            return history
        if strategy in {"risk_aware", "top_k", "random"}:
            return c.risk_score
        return risk_weight*c.risk_score + coverage_weight*c.coverage_fraction + diversity_weight*dependency + .1*history
    # Random is an equal-budget baseline over the entire pool, independent of
    # model risk. Evidence-based strategies reject zero/very low relevance.
    eligible = pool if strategy == "random" else [c for c in pool if value(c) > 0 and value(c) >= min_risk]
    if strategy == "random":
        ordered = eligible.copy()
        random.Random(seed).shuffle(ordered)
    elif strategy == "top_k":
        ordered = sorted(eligible, key=lambda c: (-c.risk_score, c.test_file))[:top_k]
    else:
        # Hybrid/risk policies reserve the opportunity to run directly affected
        # tests first; baseline strategies retain their independent ordering.
        ordered = sorted(eligible, key=lambda c: (
            -(int(c.is_direct_candidate) if strategy in {"hybrid", "risk_aware"} else 0),
            -value(c)/c.estimated_duration, c.test_file))
    selected = []
    total = 0.0
    for candidate in ordered:
        if total + candidate.estimated_duration <= budget:
            selected.append(candidate)
            total += candidate.estimated_duration
    score_total = sum(c.risk_score for c in pool)
    selected_score = sum(c.risk_score for c in selected)
    warnings = sorted({warning for c in pool for warning in c.warnings})
    warnings.append("Runtime is an estimate; process startup, fixtures, and runtime variation can change actual execution time.")
    from .explainer import explain_candidate
    selected_names = {c.test_file for c in selected}
    explanations = [explain_candidate(c, c.test_file in selected_names,
        100*sum(other.risk_score <= c.risk_score for other in pool)/len(pool)) for c in pool]
    return SelectionResult(selected, total, budget, None, None, len(pool)-len(selected), strategy,
        scoring_mode, selected_score/score_total if score_total else 0.,
        selected_score/len(selected) if selected else 0., warnings, explanations)


def _select_model_artifact(model_artifacts):
    for name in ("changeguard_hybrid_calibrated", "gradient_boosting_calibrated", "gradient_boosting", "global-gradient_boosting",
                 "random_forest_calibrated", "random_forest", "global-random_forest",
                 "logistic_regression_calibrated", "logistic_regression", "global-logistic_regression"):
        if name in model_artifacts and model_artifacts[name].is_file():
            return name, model_artifacts[name]
    return None


def _predict_risk_scores(model_data, X):
    model = model_data.get("calibrated_model", model_data.get("pipeline")) if isinstance(model_data, dict) else model_data
    return model.predict_proba(X)[:, 1]


def _prior_coverage(repo_path, revision, mapping):
    if not mapping:
        return None, {}, []
    from .git_analyser import first_parent, resolve_commit
    from .line_coverage import changed_line_coverage
    from .utils import run_command
    try:
        common = run_command(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo_path).strip()
        if mapping.get("repository_git_dir") != common:
            raise ValueError("Coverage repository identity is missing or different.")
        if mapping.get("commit_sha") != first_parent(repo_path, resolve_commit(repo_path, revision)):
            raise ValueError("Prediction requires coverage from the first parent, not target or stale coverage.")
        overlap = changed_line_coverage(repo_path, revision, mapping)
        return mapping, overlap["fractions"], (["Added lines have no prior execution coverage."] if overlap["unmeasurable_new_lines"] else [])
    except ValueError as exc:
        return None, {}, [f"Coverage ignored: {exc}"]


def build_candidates(repo_path, revision, model_artifacts, feature_rows,
        coverage_mapping=None, history_outcomes=None, *, allow_cold_start=False,
        unknown_duration_seconds=10.0, model_name=None, use_ml=True):
    import numpy as np

    from .artifacts import load_artifact
    from .config_manager import current_config
    from .feature_builder import build_commit_feature_rows
    from .git_analyser import resolve_commit
    from .git_snapshot import python_snapshot
    from .model import FEATURE_COLUMNS, _matrix
    from .utils import stable_id
    effective_config = current_config(repo_path)
    config = effective_config.model
    if _finite(unknown_duration_seconds, "unknown_duration_seconds") <= 0:
        raise ValueError("unknown_duration_seconds must be positive")
    sha = resolve_commit(repo_path, revision)
    _, tests, _ = python_snapshot(repo_path, sha)
    accepted_coverage, fractions, warnings = _prior_coverage(repo_path, sha, coverage_mapping)
    rows = build_commit_feature_rows(repo_path, sha, None, history_outcomes)
    # External CSV is supplementary input, never a source of arbitrary test
    # paths. Only one exact-revision file-level row is accepted per known test.
    supplied = {}
    ambiguous = set()
    for row in feature_rows:
        test = row.get("test_file")
        if row.get("commit_sha") != sha or test not in tests:
            continue
        if row.get("test_id") or test in supplied or test in ambiguous:
            warnings.append("Ambiguous/function-level CSV rows ignored; rebuilt commit features were used.")
            supplied.pop(test, None)
            ambiguous.add(test)
            continue
        supplied[test] = row
    # Only costs can be supplemented: all predictive evidence is rebuilt at
    # the requested revision, preventing stale/future CSV signals.
    measured = [float(r["expected_test_duration_seconds"]) for r in rows if r.get("expected_test_duration_seconds") is not None]
    positive_costs = [n for n in measured if math.isfinite(n) and n > 0]
    default_cost = max(unknown_duration_seconds, median(positive_costs) if positive_costs else 0)
    for row in rows:
        row["coverage_for_changed_code"] = fractions.get(row["test_file"])
    selected = _select_model_artifact(model_artifacts) if use_ml else None
    if use_ml and selected is None:
        warnings.append("No supported model artifact found; dependency/coverage fallback applied.")
    if model_name:
        if model_name not in model_artifacts:
            raise ValueError(f"Requested model artifact not found: {model_name}")
        selected = (model_name, model_artifacts[model_name]) if use_ml else None
    predictions = None
    distribution = None
    calibrated = False
    calibration_summary = {}
    model_threshold = None
    if selected:
        try:
            data = load_artifact(selected[1])
            if not isinstance(data, dict) or data.get("features") != FEATURE_COLUMNS:
                raise ValueError("Artifact feature schema missing or incompatible")
            predictions = np.asarray(_predict_risk_scores(data, _matrix(rows))) if rows else np.array([])
            if predictions.shape != (len(rows),) or not np.isfinite(predictions).all() or ((predictions < 0) | (predictions > 1)).any():
                raise ValueError("Invalid model probabilities")
            if data.get("distribution_guard") is not None and rows:
                distribution = data["distribution_guard"].assess(_matrix(rows))
            else:
                warnings.append("This artifact has no trained distribution detector; OOD status is unavailable.")
            calibration_summary = data.get("calibration", {})
            calibrated = calibration_summary.get("method") in {"platt", "isotonic"}
            model_threshold = data.get("threshold")
            warnings.append(f"Model artifact: {selected[0]}; preference is configured, not a performance guarantee.")
        except Exception as exc:
            warnings.append(f"Model unavailable; dependency fallback: {type(exc).__name__}: {exc}")
            predictions = None
    candidates = []
    for index, row in enumerate(rows):
        test = row["test_file"]
        notes = list(warnings)
        direct = bool(row["test_is_direct_candidate"])
        indirect = bool(row["test_is_indirect_candidate"])
        depth = int(row["dependency_distance"])
        fraction = fractions.get(test, 0.0)
        historical_rate = row.get("recent_failure_rate")
        has_history = int(row.get("historical_outcome_count") or 0) >= 3
        ood = bool(distribution["is_ood"][index]) if distribution is not None else None
        distribution_score = float(distribution["distribution_score"][index]) if distribution is not None else None
        ml = predictions is not None and (has_history or allow_cold_start) and not ood
        if ml:
            probability = float(predictions[index])
            ambiguity = -sum(p * math.log2(p) for p in (probability, 1-probability) if p > 0)
            if ambiguity > config.uncertainty_threshold:
                ml = False
                notes.append("Predictive ambiguity exceeded configured threshold; fallback applied.")
        if ood:
            notes.append("Training distribution detector flagged unfamiliar features; dependency/coverage fallback applied.")
        mode = f"ml_model:{selected[0]}" if ml else "dependency_fallback"
        risk = float(predictions[index]) if ml else (0.9 if direct else .5/max(1, depth) if indirect else 0.)
        if not ml and fraction:
            risk = max(risk, fraction)
        if not ml and config.fallback_policy == "coverage_only":
            risk = fraction
        elif not ml and config.fallback_policy == "history_only":
            risk = historical_rate or 0.0
        elif not ml and config.fallback_policy == "random":
            risk = int(stable_id(f"{sha}:{test}"), 16) / (16**12 - 1)
        if not has_history:
            notes.append("Low history (fewer than 3 prior outcomes): dependency/coverage fallback applied." if not ml else "Cold-start ML explicitly enabled; scores are unvalidated for this repository.")
        duration = row.get("expected_test_duration_seconds")
        source = "historical_outcomes"
        if duration is None and accepted_coverage:
            duration = accepted_coverage.get("durations", {}).get(test)
            source = "parent_coverage"
        if duration is None:
            duration = supplied.get(test, {}).get("expected_test_duration_seconds")
            source = "supplied_exact_commit_cost"
        if duration == 0 and source in {"historical_outcomes", "parent_coverage"}:
            duration, source = default_cost, "rounded_zero_default"
            notes.append(f"Observed duration rounded to zero; using conservative {default_cost:g}s fallback, not a fabricated measurement.")
        if duration in (None, "", "None", "null"):
            duration, source = default_cost, "unknown_default"
            notes.append(f"Unknown test duration: using configurable {default_cost:g}s estimate per test file.")
        duration = _finite(duration, f"duration for {test}")
        if duration <= 0:
            raise ValueError(f"Duration for {test} must be positive")
        overhead = effective_config.budget.process_overhead_seconds if source in {"historical_outcomes", "parent_coverage"} else 0.0
        duration += overhead
        if overhead:
            notes.append(f"Includes {overhead:g}s configured per-file process overhead; this allowance is an estimate, not a measurement.")
        parts = [f"{'Direct' if direct else 'Indirect' if indirect else 'No'} static dependency link (distance={depth})",
                 f"Prior changed-line coverage: {fraction:.1%}",
                 f"{'Model risk score:' if ml else 'Heuristic relevance score:'} {risk:.3f}",
                 f"Estimated duration: {duration:g}s ({source})"]
        if historical_rate is not None:
            parts.append(f"Prior failure rate: {historical_rate:.1%}")
        parts.append(f"Historical co-change count: {int(row.get('historical_cochange_frequency') or 0)}")
        candidates.append(TestCandidate(test, risk, duration, depth, direct, indirect, fraction,
            historical_rate, int(row.get("historical_cochange_frequency") or 0), parts, source, mode, tuple(notes),
            float(predictions[index]) if ml else None, bool(calibrated and ml), not has_history,
            ood, distribution_score, model_threshold, calibration_summary if ml else {}, overhead))
    return candidates


def build_dependency_candidates(repo_path, revision, feature_rows, coverage_mapping=None, history_outcomes=None):
    return build_candidates(repo_path, revision, {}, feature_rows, coverage_mapping, history_outcomes, use_ml=False)


def compute_coverage_for_changed_code(coverage_mapping, changed_files):
    """Legacy file-level overlap; normal recommendations use changed-line coverage."""
    sources = {r["path"] for r in changed_files if r["path"].endswith(".py")}
    return {test: sum(bool(files.get(path)) for path in sources)/len(sources) if sources else 0.
            for test, files in coverage_mapping.get("coverage_mappings", {}).items()}


def recommend_tests(repo_path, revision, budget_seconds, model_dir, dataset_path=None,
        coverage_path=None, outcomes_path=None, *, strategy="hybrid", top_k=10, min_risk=.05,
        unknown_duration_seconds=10., allow_cold_start=False, model_name=None, seed=42):
    _finite(budget_seconds, "budget_seconds")
    from .git_analyser import resolve_commit
    revision = resolve_commit(repo_path, revision)
    _finite(min_risk, "min_risk", 0, 1)
    if strategy not in STRATEGIES or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("Choose a supported strategy and a positive integer top_k.")
    def read(path):
        if path is None:
            return None
        if not path.is_file():
            raise ValueError(f"Input file does not exist: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    rows = []
    if dataset_path is not None:
        import csv
        if not dataset_path.is_file():
            raise ValueError(f"Dataset file does not exist: {dataset_path}")
        with dataset_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    artifacts = {path.stem: path for path in model_dir.glob("*.joblib")}
    candidates = build_candidates(repo_path, revision, artifacts, rows, read(coverage_path), read(outcomes_path),
        allow_cold_start=allow_cold_start, unknown_duration_seconds=unknown_duration_seconds,
        model_name=model_name, use_ml=strategy in {"hybrid", "risk_aware", "top_k", "random"})
    modes = {c.scoring_mode for c in candidates}
    mode = next(iter(modes)) if len(modes) == 1 else "mixed_ml_and_dependency_fallback" if modes else "dependency_fallback"
    result = greedy_knapsack_selection(candidates, budget_seconds, scoring_mode=mode,
        strategy=strategy, top_k=top_k, min_risk=min_risk, seed=seed)
    diagnostics = []
    if not candidates:
        diagnostics.append("No pytest-style test files were discovered at this revision. Check the repository and test discovery configuration; increasing the budget cannot create test candidates.")
    if not model_dir.is_dir() and strategy in {"hybrid", "risk_aware", "top_k", "random"}:
        diagnostics.append(f"Model directory does not exist: {model_dir}. ML is unavailable; dependency/coverage fallback was used.")
    from .git_analyser import changed_file_records
    if not any(record["path"].endswith(".py") for record in changed_file_records(repo_path, revision)):
        diagnostics.append("This commit changes no Python files. Static Python dependency impact may be empty; choose a Python code change when evaluating impact-based selection.")
    return replace(result, warnings=[*result.warnings, *diagnostics])
