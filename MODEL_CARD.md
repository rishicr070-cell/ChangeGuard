# ChangeGuard model scope

The current local benchmark contains 22,779 commit/test rows across 294 usable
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
