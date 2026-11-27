# Completed dataset expansion - 28 November 2026

| Measure | Previous corpus | Expanded corpus |
|---|---:|---:|
| Labelled task/test rows | 6,377 | 22,779 |
| Usable benchmark tasks | 50 | 294 |
| Python repositories | 11 | 12 |
| Failing-test labels | 127 | 961 |

Processed all 300 downloaded SWE-bench Lite test tasks. Six produced no
resolvable labels; no repository/commit processing exceptions occurred. Of the
294 tasks with usable rows, 251 have both failing and passing labels.
The remaining tasks have only one observed class after test-ID resolution.

This expands task count and failure evidence substantially. It does not fulfil
the separate target of collecting real CI evidence from 100-200 repositories.
SWE-bench Lite annotations remain benchmark supervision, not locally executed CI.

## Outputs

- `data/datasets/swe-bench-expanded.csv`: built training dataset.
- `data/datasets/swe-bench-expanded.summary.json`: build counts/exclusions.
- `reports/expanded-dataset-audit.json`: label and duplicate validation plus
  repository-level row counts. No duplicate repository/task/test keys found.
- `reports/expanded/phase4-cross-project-comparison.json`: 12 held-out repository
  folds comparing three classifiers with dependency, history, and hybrid scores.
- `models/expanded/global-logistic_regression.joblib`
- `models/expanded/global-random_forest.joblib`
- `models/expanded/global-gradient_boosting.joblib`

All three classifiers were evaluated with a repository held out and subsequently
retrained on the full expanded corpus. These are candidate artifacts in their
own directory; existing default models remain available.

## Measured result on the expanded corpus

At the current 0.5 operating threshold, hybrid mean F1 is 0.114568 and
dependency-only mean F1 is 0.089949. Dependency recall is higher (0.675587 versus
0.416506), illustrating the precision/recall tradeoff. Classifier-only F1 scores:
Logistic Regression 0.083823, Random Forest 0.057515, Gradient Boosting 0.049342.
There is no claim that all classifiers improved. This is a different evaluation
corpus from the earlier pilot; its metrics are not a controlled before/after
measurement of training-data benefit. Prediction quality remains limited.

## Collection improvements

- Read historical Python source from Git objects, avoiding disk-heavy worktrees
  for static benchmark extraction.
- Cache import extraction for unchanged code across historical revisions.
- Cache completed task rows with input hashes so collection can resume.
- Resolve unittest class/method identifiers and unambiguous bare test function
  names. This enabled usable SymPy rows, adding mathematical software coverage.
- Never guess a file when a bare function name occurs in multiple test files.
- Stream progress to `swe-bench-expanded.progress.json`.
- Dashboard training tab defaults to the expanded CSV when present.

The Git-snapshot implementation is tested against a clean checkout and ignores
dirty working-tree files. The full suite passes 40 tests.

## Real pytest pilot, kept separate

Requests collection finished three historical revisions with 635 test results
observed per revision. 206 persistent failing tests were excluded by the existing
filter, with many related to network/proxy dependencies. The resulting file-level
pilot dataset is `data/datasets/requests-real-pilot.csv` (39 rows, 21 labelled).
It is not mixed into the benchmark or counted as an additional repository.
Its failure labels require review before any promotion into training data.

## Run using the expanded candidate models

```powershell
python -m changeguard.cli recommend --repo "C:\path\to\python-repo" --commit HEAD --budget-seconds 120 --model-dir models/expanded
```

In Streamlit, set Model Directory to `D:\Projects\DebtGraph - AIML\models\expanded`.
The dataset field should show `swe-bench-expanded.csv` in the Training tab.

## Reproduce or resume

```powershell
python -m changeguard.cli build-swe-bench-dataset --records data/benchmarks/swe-bench-lite-all.jsonl --output data/datasets/swe-bench-expanded.csv
python scripts/audit_dataset.py data/datasets/swe-bench-expanded.csv --output reports/expanded-dataset-audit.json
```
