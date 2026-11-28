
import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from test_pipeline import make_repository

from changeguard.calibration import (
    bootstrap_confidence_intervals,
    calibrate_model,
    evaluate_model_comprehensive,
    expected_calibration_error,
)
from changeguard.model import FEATURE_COLUMNS
from changeguard.selector import TestCandidate, build_candidates, greedy_knapsack_selection
from changeguard.uncertainty import (
    CalibratedUncertaintyEstimator,
    UncertaintyResult,
    select_with_fallback,
)


class Scores:
    def predict_proba(self, X):
        scores = np.asarray(X)[:, 0]
        return np.column_stack([1-scores, scores])


def test_temporal_partition_keeps_shared_base_commits_together():
    from changeguard.calibrated_training import partition_groups, temporal_partition
    rows = [{"repository_id": "repo", "task_id": str(i), "commit_sha": str(i//2),
             "committed_at": f"2025-01-{i+1:02d}"} for i in range(10)]
    training, validation = temporal_partition(rows)
    assert set(partition_groups(training)).isdisjoint(partition_groups(validation))
    assert max(r["committed_at"] for r in training) <= min(r["committed_at"] for r in validation)


def test_calibration_does_not_refit_base_and_labels_fit_diagnostics():
    X = np.array([[0.], [.2], [.8], [1.]])
    y = np.array([0, 0, 1, 1])
    base = LogisticRegression().fit(X, y)
    before = base.coef_.copy()
    calibrated, result = calibrate_model(base, X, y, "platt")
    np.testing.assert_array_equal(before, base.coef_)
    assert result.evaluation_scope == "calibration_fit_diagnostics_not_independent_test"
    assert np.isfinite(calibrated.predict_proba(X)).all()
    with pytest.raises(ValueError, match="Unsupported"):
        calibrate_model(base, X, y, "typo")
    with pytest.raises(ValueError, match="cv"):
        calibrate_model(base, X, y, cv=3)


def test_rankings_are_computed_per_task_and_unknown_costs_are_not_invented():
    X = np.array([[.9], [.8], [.7], [.1]])
    result = evaluate_model_comprehensive(Scores(), X, np.array([0, 1, 1, 0]),
        k_values=[1], groups=["a", "a", "b", "b"])
    assert result.recall_at_k[1] == .5
    assert result.ranking_group_count == 2
    assert result.recall_at_budget == {}
    assert result.budget_unavailable_reason


def test_budget_metrics_use_the_production_selection_policy():
    result = evaluate_model_comprehensive(Scores(), np.array([[.7], [.8]]), np.array([1, 0]),
        np.array([1., 10.]), budget_values=[10.], groups=["one", "one"])
    assert result.recall_at_budget[10.] == 1.


def test_bootstrap_resamples_whole_clusters():
    X = np.array([[.1], [.2], [.3], [.4]])
    seen = []
    def metric(y, pred, probabilities):
        for a, b in ((.1, .2), (.3, .4)):
            assert np.count_nonzero(probabilities == a) == np.count_nonzero(probabilities == b)
        seen.append(1)
        return float(np.mean(pred == y))
    interval = bootstrap_confidence_intervals(Scores(), X, np.array([0, 1, 0, 1]),
        metric, n_bootstrap=20, groups=["a", "a", "b", "b"])
    assert len(seen) == 20 and interval[0] <= interval[1]
    with pytest.raises(ValueError, match="groups"):
        bootstrap_confidence_intervals(Scores(), X, np.array([0, 1, 0, 1]), metric)


@pytest.mark.parametrize("probabilities", [[-.1, .5], [float("nan"), .5], [1.1, .3]])
def test_invalid_calibration_probabilities_rejected(probabilities):
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0, 1]), np.array(probabilities))


def test_uncertainty_does_not_claim_fabricated_correctness_confidence():
    estimator = CalibratedUncertaintyEstimator(Scores())
    result = estimator.predict_with_uncertainty(np.array([[.5], [.9]]))
    assert result[0].confidence is None
    assert result[0].epistemic_uncertainty is None
    assert result[0].predictive_entropy > result[1].predictive_entropy


def test_all_uncertainty_fallback_policies_work_and_preserve_metadata():
    candidates = [TestCandidate("test_a.py", .9, 1., -1, False, False, 0., None, 0, [], duration_source="measured"),
                  TestCandidate("test_b.py", .8, 1., 1, True, False, 1., None, 0, [], duration_source="measured")]
    u = [UncertaintyResult(.9, None, None, None, True, None, True)]*2
    for policy in ("random", "coverage_only", "dependency_only"):
        selected, reasons = select_with_fallback(candidates, u, 2., policy)
        assert selected and reasons
        assert all(c.duration_source == "measured" for c in selected)
        if policy != "random":
            assert [c.test_file for c in selected] == ["test_b.py"]


class FlagAll:
    def assess(self, X):
        return {"is_ood": np.ones(len(X), dtype=bool), "distribution_score": np.full(len(X), -.4)}


def test_ood_guard_triggers_recommendation_fallback_and_structured_explanation(tmp_path):
    from sklearn.dummy import DummyClassifier
    repo = make_repository(tmp_path)
    model = DummyClassifier().fit(np.zeros((2, len(FEATURE_COLUMNS))), [0, 1])
    path = tmp_path / "gradient_boosting_calibrated.joblib"
    joblib.dump({"pipeline": model, "features": FEATURE_COLUMNS,
        "calibration": {"method": "platt"}, "distribution_guard": FlagAll()}, path)
    candidates = build_candidates(repo, "HEAD", {path.stem: path}, [], allow_cold_start=True)
    assert candidates[0].is_ood
    assert candidates[0].scoring_mode == "dependency_fallback"
    result = greedy_knapsack_selection(candidates, 20.)
    explanation = result.explanations[0]
    assert explanation["calibrated_confidence"] is None
    assert explanation["is_ood"] is True
    assert explanation["evidence"]["direct_dependency"] is True
    assert explanation["predicted_failure_probability"] is None



