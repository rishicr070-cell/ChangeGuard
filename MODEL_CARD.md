# ChangeGuard model scope

The active local training corpus contains **100 Python repositories, 1,317 tasks and 19,409 test-file labels**, including 4,022 failing-file examples. It combines 335 natural-bug file aggregates with 19,074 publisher-validated synthetic mutation examples. It does not represent locally executed CI histories across 100 repositories.

Five held-out folds keep fitting, calibration and test repositories separate; all 100 repositories appear in a held-out fold. Final classifiers fit on 80 repositories, with a separate 20 calibrating probabilities. Three uncalibrated baselines and four calibrated variants are exported. Scope counts include fitting and calibration, not 100 base-fitting repositories.

The expanded models use shared static change/dependency signals only. Source-specific missing histories cannot identify the dataset source. Mutation timestamps, dynamic coverage, prior failure histories and measured test durations are unavailable for the imported tasks. No chronological or arbitrary-commit CI accuracy claim is made.

Mean repository-level held-out F1 is 0.5016 for calibrated logistic regression, 0.4798 for random forest, 0.4798 for gradient boosting and 0.4832 for the hybrid. The dependency baseline is 0.4849. This is moderate performance and does not establish consistent ML superiority. Older case-level scores below are not directly comparable to these file-level scores.

The active receipt selects `models/scope-100-reviewed/calibrated/`; metrics are in `reports/scope-100-reviewed/cross-project-calibrated.json`. The hybrid uses a calibrated 0.8 classifier / 0.2 dependency mixture; its unsupported history component is disabled. Low-history and distribution fallback remain enabled.

The original local reference benchmark contains 22,779 commit/test rows across 294 usable
SWE-bench Lite tasks in 12 Python repositories, including 961 positive rows.
These are benchmark annotations, not arbitrary-commit CI outcomes.

Locally verified calibrated bundles cover logistic regression, random forest,
gradient boosting and a hybrid. Leave-one-repository-out mean calibrated F1 was
approximately 0.075, 0.080, 0.066 and 0.087 respectively in the saved calibrated
evaluation. These values do not establish universal prediction quality. Low
Brier scores alone are not sufficient evidence of useful ranking under imbalance.

The public source distribution does not bundle the local datasets or trained
binary artifacts. The application reports missing artifacts and uses static
dependency/prior-evidence fallback. Supply compatible artifacts and real local
outcomes to enable evidence-backed ML. Retraining and evaluation commands are
documented in README.md and MODEL_TRAINING.md.

Compare selected and full-suite outcomes on new repositories. Execution budgets
exclude environment preparation and optional full-suite comparison. Unknown test
durations are estimates; deadline enforcement and measured overruns are reported
separately. No claim of detecting every regression is made.
