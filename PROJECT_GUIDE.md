# ChangeGuard technical guide

This is a concise handoff for contributors or another coding assistant. The
[README](README.md) is the main product guide; source code and recorded evidence
take precedence over assumptions about implementation status.

## Product

ChangeGuard analyzes Python Git changes, ranks test files under an estimated
budget, executes a saved plan adaptively, and compares actual outcomes with an
optional full-suite reference. Its browser, CLI, API and CI integration call the
same core Python workflow.

Launch `python -m app.main` and open http://localhost:8501. FastAPI serves both
static frontend and job routes. No separate backend or frontend build is needed.
The optional direct `app.api:app` compatibility service is separate.

## Responsibilities

| Area | Main files |
|---|---|
| Browser | `app/static/index.html`, `workspace.js`, `workspace.css` |
| HTTP/job persistence | `app/web.py`, `app/jobs.py` |
| Command interface | `changeguard/cli.py` |
| Revision analysis | `repo_analyser.py`, `git_analyser.py`, `git_snapshot.py` |
| Impact/features | `dependency_analyser.py`, `change_analyser.py`, `feature_builder.py` |
| Evidence | `outcome_collector.py`, `coverage_collector.py`, `line_coverage.py` |
| Data sources | `benchmark_builder.py`, `benchmark_ingester.py`, `corpus.py` |
| Models | `model.py`, `calibrated_training.py`, `calibration.py`, `artifacts.py` |
| Safeguards/explanation | `uncertainty.py`, `evaluation_provenance.py`, `explainer.py` |
| Planning/execution | `selector.py`, `runner.py`, `evaluator.py` |
| Studies/delivery | `final_evaluation.py`, `ci.py`, `action.yml`, Docker/CI files |

Paths in this table are relative to `changeguard/` unless another directory is
shown. The conventional feature schema contains 14 ordered columns in `model.py`.

## Model/data truth

Four conventional calibrated bundles cover Logistic Regression, Random Forest,
Gradient Boosting and a fixed evidence hybrid. Seven selection policies are not
seven trained predictors. Graph, embedding and ranking modules are optional
research code with separate completion/evaluation needs.

The local benchmark contains 22,779 labelled rows, 294 usable tasks, 12 repositories
and 961 positives. Its labels are benchmark annotations. The candidate list of
200 repositories is not a successfully collected training corpus. Public source
excludes local datasets, binary models and raw reports.

## Evidence status

The versioned [results](evaluation/study/RESULTS.md) include a corrected
repository-held-out classification evaluation and 54 valid runtime trials on
three targets. Classifier scores remain weak. Every runtime reference passed;
recall is unknown and hybrid execution averaged 1.11% slower than full suites.
Do not reinterpret this as proven reliability, ML superiority or universal scope.

## Invariants to preserve

1. Resolve/persist immutable commits; reject stale execution plans.
2. Use only eligible earlier outcomes and matching parent coverage for prediction.
3. Keep connected task/commit groups intact and fitting windows separated.
4. Expose actual model/fallback behavior and cost/evidence provenance.
5. Never invent passing labels from missing results or infrastructure errors.
6. Keep unavailable metrics null and invalid comparisons visible.
7. Preserve independent baseline ranking in controlled studies.
8. Keep original measurement SHA/hash identities when reorganizing documentation.
9. Loading Joblib requires trusted artifacts; isolation is not a hostile-code sandbox.

## Verification and continuation

Run pytest, Ruff, the scoped mypy command in README, browser tests for UI changes,
and appropriate package/action/Docker checks when those boundaries change. CI
contains Windows/Linux tests, package, quality, browser, action and Docker jobs.

Focus future quality work on natural failing commits, richer prior evidence,
diverse held-out targets, startup overhead and separately validated research
models. Do not retrain on final target outcomes to improve a published score.
See [MODEL_QUALITY.md](MODEL_QUALITY.md) and the feature-specific documentation.
