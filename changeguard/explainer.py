"""Structured, evidence-bound explanations without fabricated confidence."""


def explain_candidate(candidate, selected, percentile):
    return {
        "test": candidate.test_file, "selected": selected,
        "predicted_relevance": candidate.risk_score,
        "predicted_failure_probability": candidate.failure_probability,
        "calibrated": candidate.is_calibrated,
        "calibrated_confidence": None,
        "confidence_note": "Failure probability is not the probability that this individual prediction is correct.",
        "ranking_percentile": percentile,
        "decision_threshold": candidate.model_threshold,
        "low_history_warning": candidate.low_history,
        "is_ood": candidate.is_ood,
        "distribution_score": candidate.distribution_score,
        "reasons": candidate.explanation_parts,
        "evidence": {"dependency_distance": candidate.dependency_distance,
            "direct_dependency": candidate.is_direct_candidate, "indirect_dependency": candidate.is_indirect_candidate,
            "prior_changed_line_coverage": candidate.coverage_fraction,
            "prior_failure_rate": candidate.historical_failure_rate,
            "cochange_count": candidate.cochange_frequency,
            "duration_seconds": candidate.estimated_duration, "duration_source": candidate.duration_source,
            "estimated_process_overhead_seconds": candidate.estimated_process_overhead_seconds},
        "warnings": list(candidate.warnings),
    }

