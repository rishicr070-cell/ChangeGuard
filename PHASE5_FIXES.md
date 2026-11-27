# Phase 5 corrections

The selector now implements seven reproducible policies: hybrid, risk_aware,
top_k, random, dependency_only, coverage_only, and history_only. Each uses the
same unique test-file pool and respects its estimated time budget. Hybrid and
risk-aware policies consider direct impacts first; top-K and the baseline
policies retain independent rankings. Random selection has an explicit seed
and considers the full pool for a fair equal-budget baseline.

## Correctness changes

- Reject non-finite/negative budgets, non-positive/non-finite durations, invalid
  relevance scores, invalid strategy names, and invalid K values.
- Deduplicate identical candidates; reject conflicting duplicates.
- Report exact accumulated estimated time without rounding it above the budget.
- Apply a configurable minimum relevance; unrelated fallback tests receive zero
  dependency relevance. Evidence-based policies exclude zero-value candidates.
- Unknown costs use an explicit configurable 10-second-per-file estimate or a
  larger observed median, with warnings. They no longer silently assume one
  second. Historical outcome costs and valid parent-coverage costs take priority.
- Normalise JUnit class IDs back to actual test files and sum case durations.
- Rebuild current features and test paths from the requested Git revision.
  Dirty working-tree code cannot determine historical recommendation candidates.
- CSV rows cannot introduce nonexistent test files. Function-level or duplicate
  CSV costs are ignored rather than selecting/charging a file multiple times.
  Only unambiguous exact-commit file-level costs supplement rebuilt features.
- Consume changed-line overlap from the new line-coverage utility, validating
  repository identity and requiring the first-parent revision for prediction.
  Target-commit or stale coverage is ignored with a warning. Empty line lists
  provide no coverage evidence. The historical dataset builder applies the same
  prior-evidence checks.
- Coverage collection records repository Git identity. Its legacy per-test
  flags are documented aliases: both use observed pytest execution contexts in
  one run. Class duration parsing is corrected.
- Fewer than three prior outcome observations triggers dependency/coverage
  fallback. Cold-start ML is an explicit experimental opt-in.
- Validate artifact feature names/order and prediction shape/range. Corrupted or
  incompatible model artifacts trigger an explained fallback. Calibrated model
  export now includes feature metadata.
- Users can explicitly choose a model artifact in CLI/API/dashboard. Automatic
  preference is disclosed as compatibility preference, not a claim that a model
  won validation. An independent OOD detector is not implied by this fallback.
- Historical outcomes used for inference are ordered chronologically and limited
  to ancestor commits; explanation rates no longer reaggregate future outcomes.

## Honest result fields

`regression_recall_estimate` and `precision_estimate` are retained as JSON null
for compatibility. They are not measurable without execution outcomes.
`selected_score_share` and `mean_selected_score` are explicitly score summaries.
The dashboard labels them accordingly and displays evidence/runtime warnings.
No calibrated-confidence or actual regression-detection guarantee is asserted.

## Usage

```powershell
python -m changeguard.cli recommend --repo "C:\path\to\repo" --budget-seconds 120 --strategy hybrid --unknown-duration-seconds 20
python -m changeguard.cli recommend --repo "C:\path\to\repo" --budget-seconds 120 --strategy random --seed 42
python -m changeguard.cli recommend --repo "C:\path\to\repo" --budget-seconds 120 --strategy top_k --top-k 10
```

To deliberately test cold-start ML, add `--allow-cold-start`. Choose an artifact
using `--model-name global-random_forest --model-dir models/expanded`.

Existing coverage JSON without repository identity must be recollected. For
prediction, collect coverage at the parent of the change under analysis, then
provide it using `--coverage`. Target coverage is retrospective evidence, not
information available before deciding which target tests to run.

## Verification

Regression tests cover invalid input, hard budget arithmetic, direct impacts,
zero relevance, all seven strategies, deduplication, CSV contamination, low
history, corrupted/incompatible models, prior coverage and costs, class-based
JUnit durations, API forwarding, and honest dashboard metrics.
The real pytest/coverage-to-recommendation smoke report is
`reports/phase5-coverage-smoke.json`.
The complete suite passes 62 tests, including 22 Phase 5 regression cases.
Dashboard collection requests first-parent coverage; root commits report missing
parent coverage and can still use the static fallback.

Runtime remains an estimate: interpreter startup, fixtures, scheduling and test
variability can change actual execution time. Selection is a greedy heuristic;
it does not claim a mathematically optimal knapsack solution. Dedicated execution
and full-suite comparison are separate Phase 7 work.
