# Model quality work - 27 November 2026

**Update, 28 November:** The expanded benchmark is now built: 22,779 labelled
rows, 294 usable tasks, 12 repositories, and 961 positive labels. Three candidate
classifiers were retrained and evaluated over 12 held-out repository folds.
See `DATASET_EXPANSION.md` for current results and paths. The sections below
describe the earlier 27 November snapshot and are retained as historical notes.

## Verified improvements

- Fixed the calibrated cross-project hybrid aggregation crash; 11 folds now complete.
- Calibration train/validation boundaries now keep each repository/task together.
- Fixed historical feature collection for non-HEAD commits and excluded outcomes
  which are not from an ancestor of the analysed commit.
- Added a separate experiment for all three classifiers: equal task/class weights,
  three validation-only parameter choices per classifier, Platt calibration,
  validation threshold selection, validation permutation feature importance,
  and per-task recall at 10%, 25%, and 50% of tests.
- The experiment includes dependency and seeded random ranking baselines.
- Original global artifacts are preserved; experimental artifacts are held-out-fold
  models stored under `reports/quality-v2/`, not promoted production models.
- Coverage collection now checks out the requested revision in an isolated Git
  worktree and uses pytest execution contexts to avoid assigning whole-suite
  coverage to every test. Verified on Flask: 21 test files have coverage mappings.
- Added a revision-checked changed-line overlap utility in `line_coverage.py`.
  It distinguishes parent coverage (prior evidence) from target coverage
  (retrospective evidence). It is not yet wired into every training pathway.

## Measured comparison on the existing 50-task corpus

| Model | Previous mean F1 | New mean F1 | Previous PR-AUC | New PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.06043 | 0.07984 | 0.05305 | 0.07836 |
| Random Forest | 0.06729 | 0.09052 | 0.04144 | 0.05448 |
| Gradient Boosting | 0.06743 | 0.07546 | 0.03981 | 0.05797 |

These are results of changed training/threshold procedures on the same dataset,
not evidence of generalisation to 200 repositories. Precision remains low.
Selecting the top quarter of tests catches only about 26-27% of failures in
this experiment. That is not yet a useful CI test-reduction claim.

## Actual data status

- Existing built training corpus: 6,377 rows, 50 tasks, 11 repositories.
- Downloaded additional benchmark records: all 300 SWE-bench Lite test tasks,
  spanning 12 repositories, at `data/benchmarks/swe-bench-lite-all.jsonl`.
  These records have not yet all been converted into feature rows.
- Discovered 200 public Python repository candidates mentioning pytest in their
  README via the GitHub API: `data/corpus/python-200.json`.
  Discovery metadata is not training data. Compatibility and usable failures
  must be verified separately. Popularity-based selection introduces bias.
- Added resumable per-repository real outcome collection with status/failure
  logging: `changeguard/corpus.py`.

## Commands

Run the reproducible classifier experiment:

```powershell
python -m changeguard.quality_experiment --dataset data/datasets/swe-bench-global-57.csv --output reports/quality-v2
```

Resume real-data collection in a bounded batch (installs repository dependencies
and runs historical pytest suites):

```powershell
python -m changeguard.corpus collect --manifest data/corpus/python-200.json --output data/corpus/collected --limit 5 --commits 3 --timeout 300
```

Review and customise install/test commands in the manifest for repositories with
special requirements. Failed setup is logged and is never a negative test label.

Build the expanded benchmark corpus (can take substantial time and disk):

```powershell
python -m changeguard.cli build-swe-bench-dataset --records data/benchmarks/swe-bench-lite-all.jsonl --output data/datasets/swe-bench-all.csv
```

## Remaining required work

- Successfully collect and validate 100-200 repositories; the candidate list
  alone does not fulfil that target.
- Obtain meaningful failed CI transitions. Recent passing commits alone do not
  train a failure predictor. Keep benchmark and real CI results separate.
- Add reruns at identical commits to estimate flakiness; persistent failures
  alone are not a flaky-test measurement.
- Add test ownership/developer history and explicit dynamic-call features.
  Execution-line coverage is observed runtime evidence, not a call graph.
- Integrate prior changed-line coverage and durations into all feature builders
  with strict chronological/revision checks.
- Evaluate test-function ranking; current runtime mappings are aggregated by
  test file and cannot distinguish functions in the same file.
- Add project-domain diversity checks and independent external evaluation.
- Validate improvements on the expanded corpus before promoting model artifacts.
- A GNN/embedding/ranker implementation is not automatically improved by this
  tabular experiment; those remain separate experiments requiring their own data
  and evaluation.
