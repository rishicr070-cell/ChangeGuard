# Phase 6: explainability, calibration and distribution checks

## Implemented corrections

- `phase6.py` now owns chronological calibrated training and repository-held-out
  evaluation; the public model functions delegate to it without duplicate logic.
- Base classifiers fit earlier training observations. Calibrators fit the later
  calibration window. The base estimator is never refitted on calibration rows.
- Task groups stay intact at temporal boundaries; supplied chronological splits
  reject shared tasks and incorrectly ordered dates when metadata is available.
- Calibration-fit Brier/ECE/reliability values are explicitly labelled fitting
  diagnostics. Independent test Brier/ECE/reliability, PR-AUC, ROC-AUC, precision,
  recall and F1 are recorded separately.
- Classification thresholds are actually selected using validation probabilities;
  reports and exported bundles retain the selected value.
- Precision/recall at K are macro-averaged within tasks. Time-budget metrics call
  the actual Phase 5 risk-aware selector separately for each task. No fake one-
  second costs are substituted: missing durations produce an unavailable reason.
- Task-cluster F1 bootstrap intervals are computed, preserving test rows belonging
  to each task. Cross-project reports also bootstrap intact repository results.
  These are descriptive resampling intervals, not individual-test confidence.
- Ablations use the same base fitting/class-weight procedure, calibration method,
  validation threshold procedure and evaluation grouping as the full model.
- Cross-project calibration now exports genuine calibrated Logistic Regression,
  Random Forest, Gradient Boosting and hybrid bundles. The hybrid's entire fixed
  evidence mixture is calibrated, not merely its underlying classifier.
- Exported base classifiers use earlier 80% of task groups; later 20% calibrate
  them. It would invalidate calibration to then refit their base on all rows.
- Bundles include feature schema, validation threshold, calibration diagnostics,
  task counts and an Isolation Forest distribution guard fitted on training
  features only, with scaling fitted on that same training set.
- The recommendation path runs this guard and falls back to dependency/coverage
  evidence for detected distribution shifts. Missing guards in legacy models are
  explicitly reported; low-history fallback continues to apply independently.
- `explainer.py` produces structured explanations for selected and unselected
  candidates: evidence, ranking percentile, duration provenance, failure
  probability where available, calibration status, low-history flag, OOD flag,
  distribution score, model threshold and reasons.
- A failure probability is not the probability of a correct prediction.
  `calibrated_confidence` remains null rather than fabricating that number.
  The old fixed 0.1/0.5 epistemic uncertainty constants have been removed.
  Predictive entropy is reported as ambiguity; unknown uncertainty components
  remain null. All three uncertainty fallback policies now work and preserve
  candidate metadata. Unknown policies/methods fail clearly.
- MC Dropout restores layer state and enables dropout without updating batch-norm
  statistics. Neural helpers remain optional research tools and have not been
  trained/evaluated by this conventional-model calibration run.
- Unknown calibration methods raise errors. The unused `--cv` option now produces
  an explicit unsupported-option error; callers should use temporal splits.
- Dashboard recommendations show structured evidence/probability/fallback status.
  The Reports view finds nested reports, compares independent Brier/ECE against
  uncalibrated models, and plots held-out reliability curves with bin counts.

## Verified outputs

Expanded corpus: 22,779 rows / 294 tasks / 12 repositories.
Completed 12 repository-held-out folds using Platt calibration.

- Report: `reports/phase6-v2/phase6-cross-project-calibrated.json`.
- Calibrated artifacts: `models/phase6-v2/` (four Joblib bundles).
- End-to-end recommendation: `reports/phase6-recommendation-smoke.json`.
- All four bundles load and return finite probability arrays summing to one.
- Real Flask recommendation: calibrated hybrid used; 40 structured explanations,
  six selected test files under the configured estimated budget.
- Full test suite: 74 passing tests; compile checks pass.

Independent mean calibrated Brier/ECE from the 12 folds:

| Model | Brier | ECE |
|---|---:|---:|
| Logistic Regression | 0.03372 | 0.02557 |
| Random Forest | 0.03368 | 0.02510 |
| Gradient Boosting | 0.03368 | 0.02485 |
| Hybrid | 0.03357 | 0.02402 |

These values concern benchmark probability quality. They do not establish broad
production accuracy or calibrated performance on every new repository. The
distribution detector is a statistical safeguard, not proof that all unfamiliar
repositories will be detected. Benchmark durations remain missing, so actual
time-savings claims still require the Phase 7 execution study.

## Run

```powershell
python -m changeguard.cli evaluate-calibrated --dataset data/datasets/swe-bench-expanded.csv --method platt
python -m changeguard.cli recommend --repo "C:\path\to\repo" --budget-seconds 120 --model-dir models/phase6-v2
```

Set the dashboard Model Directory to `D:\Projects\DebtGraph - AIML\models\phase6-v2`.
The default remains safe fallback when fewer than three prior test outcomes exist.
For an explicit cold-start experiment, add `--allow-cold-start`; OOD fallback
still applies. Select the nested Phase 6 report in the dashboard Reports tab.
