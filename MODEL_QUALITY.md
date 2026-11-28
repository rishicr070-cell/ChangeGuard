# Model quality and evidence gaps

## Current evidence

The built benchmark has 22,779 labelled rows, 294 tasks, 12 repositories and
961 positive rows. Current calibrated evaluation completes 12 repository-held-out
folds. Its full model metrics are published in
[evaluation/study/RESULTS.md](evaluation/study/RESULTS.md).

| Model | Mean F1 | Mean PR-AUC |
|---|---:|---:|
| Logistic Regression | 0.0753 | 0.0567 |
| Random Forest | 0.0804 | 0.0780 |
| Gradient Boosting | 0.0662 | 0.0635 |
| Calibrated hybrid | 0.0873 | 0.0762 |

Scores remain weak. Low Brier/ECE on an imbalanced dataset does not establish
useful failure ranking. The runtime study also does not establish ML superiority:
it contains no natural failing targets and hybrid mean execution savings were
negative. No model was promoted based on those final outcomes.

## Implemented quality controls

- Connected task/commit grouping, normalized chronological boundaries and
  validation against fitting overlap.
- Validation-only threshold selection and later-window probability calibration.
- Independent classification/calibration diagnostics and repository-held-out folds.
- Balanced conventional estimators and an additional task/class-balanced experiment.
- Feature-schema, probability-shape and distribution checks before inference.
- Prior-evidence-only history/coverage features and explicit missing signals.
- Reproducible ranking baselines and real measured execution comparisons.
- Structured abstention/fallback rather than fabricated confidence.

`changeguard.quality_experiment` provides a separate experiment with task/class
weights, validation-only parameter choices, calibration, thresholds, permutation
importance and per-task ranking metrics. Its outputs are experimental artifacts,
not automatically promoted production models:

```powershell
python -m changeguard.quality_experiment --dataset data/datasets/swe-bench-expanded.csv --output reports/quality-experiment
```

## Work required for stronger claims

Collect validated natural failing transitions across diverse independently held-out
repositories. Add prior changed-line coverage, measured test costs and trustworthy
failure histories. Reruns can measure flakiness; explicit ownership and dynamic-call
signals require their own collection. Preserve training/calibration/test separation
while comparing richer feature groups and their ablations.

Investigate lower-overhead or function-level execution, since per-file process
startup can dominate small suites. Evaluate failures detected against actual time
and report incomplete runs. Complete and separately evaluate graph/embedding/ranking
experiments before asserting an improvement from their presence.

A 200-repository discovery list does not fulfill this collection requirement.
There is no defensible promise of maximum accuracy or support for every GitHub
repository. See [DATASETS.md](DATASETS.md) and [EVALUATION.md](EVALUATION.md).
