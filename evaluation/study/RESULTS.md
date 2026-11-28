# Measured classification and execution results

Completed 28 November 2026 with implementation `ddb8939c71f799ad4be6e39685a34e38908eca80`.
The study completed all 54 planned trials across three held-out public repositories and seven methods. Two repetitions were used; random selection used seeds 17, 42 and 91. Each selection received a 10-second budget.

**This is a preliminary runtime study. Failure-detection quality is not established:** every full-suite reference passed. Recall is unavailable, not 100%. No trained model was promoted based on these final outcomes.

## Execution time

| Method | Repository-macro time saved | 95% repository bootstrap interval | Trials |
|---|---:|---:|---:|
| coverage_only | 68.43% | [5.29%, 100.00%] | 6 |
| dependency_only | 96.88% | [90.65%, 100.00%] | 6 |
| full_suite | 0.00% | [0.00%, 0.00%] | 6 |
| history_only | 100.00% | [100.00%, 100.00%] | 6 |
| hybrid | -1.11% | [-74.38%, 88.51%] | 6 |
| ml_only | -30.11% | [-160.58%, 88.78%] | 6 |
| random | -49.56% | [-155.96%, 91.97%] | 18 |

Negative savings mean slower execution than the complete suite. Setup, analysis and model scoring are excluded, so these figures do not establish end-to-end CI speedup. Per-file pytest startup can dominate small suites. History-only may select no tests after all-passing history; its apparent savings provide no evidence of safe failure detection. Three repository clusters produce very uncertain intervals.

## Frozen cohort

| Repository | Commit | Reference cases | Excluded static candidates |
|---|---|---:|---|
| pallets/itsdangerous | `4bb03cd6819228f30079885297299fe568a62863` | 297 | None |
| pallets-eco/blinker | `42561fdf065032f5c39aea04d8c3fb4db93f73f3` | 25 | None |
| pypa/packaging | `8fb1b46edad14e6fa2f0af581d65d7567f70e3b0` | 64203 | tests/conftest.py, tests/property/strategies.py, tests/property/test_markers_prepared_environment.py, tests/property/test_ranges_cross_epoch.py, tests/property/test_ranges_overlapping_literals.py, tests/property/test_ranges_pep440_extended.py, tests/property/test_ranges_pubgrub.py, tests/property/test_ranges_set_algebra.py, tests/property/test_ranges_set_relations.py, tests/property/test_ranges_to_specifier_set.py, tests/property/test_specifier_comparison.py, tests/property/test_specifier_extended.py, tests/property/test_specifier_fast_match.py, tests/property/test_specifier_implied.py, tests/property/test_specifier_matching.py, tests/property/test_version_format.py, tests/property/test_version_normalization.py, tests/property/test_version_ordering.py, tests/property/test_version_releases.py |

Candidate eligibility uses configured reference test identities only. Reference pass/fail labels and durations are not selection features. Earlier-commit history and source coverage supply the historical signals. Models were trained/calibrated on different repositories, strictly before each target commit.

## Separate held-out classification benchmark

This benchmark uses 22,779 annotated rows from 294 tasks across 12 repositories. These are SWE-bench annotations, not the measured runtime cohort or arbitrary-commit CI outcomes. Cross-project scores below do not demonstrate production reliability.

| Model | F1 | PR-AUC | Brier score |
|---|---:|---:|---:|
| changeguard_hybrid_calibrated | 0.0873 | 0.0762 | 0.0336 |
| gradient_boosting | 0.0662 | 0.0635 | 0.0337 |
| logistic_regression | 0.0753 | 0.0567 | 0.0337 |
| random_forest | 0.0804 | 0.0780 | 0.0337 |

The classification results remain weak. The project does not currently establish that ML beats dependency selection or works reliably on every GitHub repository. Improving this needs independently held-out natural failing commits and richer real CI evidence, followed by another frozen evaluation.

## Evidence and reproduction

- [All trial measurements](trial-results.csv)
- [Model benchmark metrics](benchmark-model-metrics.csv)
- [Portable protocol, hashes and training provenance](protocol.json)
- [Time-savings chart](time-saved.svg) and [unavailable-recall chart](failure-recall.svg)
- [Full issue list and reproduction commands](../../EVALUATION.md)
- [Implementation CI verification](https://github.com/rishicr070-cell/ChangeGuard/actions/runs/46116926608)

All nine implementation CI jobs passed, with 113 Python tests per matrix job and three browser tests. Docker build, CLI, actual execution, UI and final reporting all passed. Portable [CI](github-verification.json) and [Docker](hosted-docker-verification.json) receipts are included.

The complete local report is `output/evaluation/final-study-v3/final-report.html`. Older study directories retain diagnostic attempts and must not be quoted as final results. Raw datasets, local paths, environments and model binaries are excluded from this public summary.
