# Reproducible evaluation and reporting

ChangeGuard evaluates classification quality separately from actual test execution.
The registered runtime study compares seven methods on immutable target commits,
preserving inputs, environment identity, missing evidence and invalid attempts.

## Confirmed issues and corrections

| Issue | Correction |
|---|---|
| No final-stage command or registered study | Added `changeguard.final_evaluation` and a three-repository immutable manifest. |
| No auditable execution environment or artifact identity | Frozen manifest bytes, source implementation hash, model/evidence hashes, Python/OS, environment setup and pip freeze are recorded. |
| Experimental validation could separate tasks sharing commits; task IDs could also link multiple commits | Split connected task/commit groups, normalize timezone offsets, purge chronological overlap and validate fitting boundaries. |
| Existing artifacts could not prove held-out scope | New artifacts record training/calibration repositories, dates, row counts and row hashes. Final ML evaluation rejects unknown, overlapping or future provenance. Existing deployed models are retained. |
| Inconsistent paired runs could still publish detection metrics | Reject infrastructure errors, mismatching test identities, outcome disagreements and invalid runtimes. Repeated full-suite instability invalidates associated comparisons. |
| Adaptive execution could reorder random/baseline plans using hybrid priorities | Added `preserve_order`; final studies retain each method's ranking while adapting duration estimates and enforcing deadlines. |
| Pure ML and production hybrid were not independent comparisons | Explicit calibrated ML-only research ranking disables abstention; production hybrid retains fallback. OOD and actual ML-use fractions are exported. This research bypass is not enabled in ordinary recommendations/UI. |
| Repeated seeds/runs could inflate apparent sample size | Average within commit, then within repository. Bootstrap repository clusters; fewer than three repositories produce no interval. |
| Missing evidence and failures could disappear from tables | Record unavailable/failed/invalid trials with reasons. Export all attempts and separate identical-case matched summaries. |
| Collection timeouts aborted preparation and incomplete resumes could lose cases | Handle subprocess errors, retain successful evidence, reject changed resume commands and merge subset resumes without dropping registered cases. |
| Non-editable coverage setup could trace tests but miss the package source | Coverage uses an isolated editable source checkout after installing its declared dependencies. Final runtime trials use non-editable installs and fresh checkouts. |
| Per-function contexts were costly for a 64,000-case parameterized suite | Added observed file-level contexts, aligned with the project's test-file selection granularity; source-layout coverage avoids tracing the test harness. |
| A repository's coverage pass threshold could reject a valid measurement export | Evidence collection/export explicitly disables the pass threshold while retaining actual mappings and assertion outcomes. |
| A coverage timeout could leave subprocess descendants or read enormous logs into memory | Coverage reuses process-tree termination and bounded log tails. |
| No final CSV, standalone research charts, consolidated report or demo/viva material | Added complete JSON/CSV/HTML/Markdown output, Matplotlib SVG figures, offline demo and viva notes. |
| All-passing suites could invite unsupported accuracy claims | Missing failure recall remains unavailable. Reports distinguish runtime smoke tests, benchmark classification, synthetic demonstrations and observed failure detection. |
| Fast tests with JUnit durations rounded to zero aborted selection | Rounded-zero observations use a labelled conservative duration fallback; invalid explicit zero-cost plans remain rejected. |
| Repeated trial preparation rescanned the same Git history | A bounded immutable-commit history cache returns fresh copies, respects disabled caching and refreshes when HEAD moves. |
| Static candidates included helpers and opt-in files absent from the configured full suite | Final comparisons use the reference test-file inventory, without using its pass/fail labels or durations for selection. Excluded candidate paths are recorded. |

## Run the final evaluation

```powershell
python -m pip install -e ".[ui,evaluation]"
python scripts/train_evaluation_models.py --dataset data/datasets/swe-bench-expanded.csv --output output/evaluation/models
python scripts/prepare_final_study.py --manifest examples/final-study.json --output output/evaluation/evidence --models output/evaluation/models
python -m changeguard.final_evaluation --manifest output/evaluation/evidence/manifest.json --output output/evaluation/final-study
```

Use a new output directory for a study. Evidence preparation supports `--resume`
only when repository/commit/install/test commands are unchanged. A reporting-only
rerender requires no target test execution:

```powershell
python -m changeguard.final_evaluation --render-existing output/evaluation/final-study/final-evaluation.json --output output/evaluation/rerender
```

The frozen public manifest selects ItsDangerous, Blinker and Packaging before
looking at outcomes. Three small/medium utility/infrastructure repositories do
not represent all Python software. Coverage and historical results come only
from earlier commits. The optional `benchmark_report` manifest field adds an
existing repository-held-out report and its hash as a separate evidence section.

The implementation also normalizes time zones before comparing training windows;
ISO timestamp strings with different offsets must not be ordered lexically.

## Result interpretation

`final-evaluation.json` contains every attempt and exclusion. `trial-results.csv`
contains timings, file counts, observed recall, reduction, OOD and ML-use fractions.
`time-saved.svg` and `failure-recall.svg` include actual repository-cluster intervals
where supported; unavailable measurements are labelled. `FINAL_REPORT.md` and
`final-report.html` describe the evidence and limitations. A benchmark input also
produces `benchmark-model-metrics.csv`.

Negative time savings are retained: launching one pytest process per file can
cost more than a small full suite. A history-only method selecting no files after
all-passing history is not proof of reliable regression detection. The report
shows those file counts and leaves unobserved failure recall unavailable.

Execution-time savings exclude analysis/model-scoring time as well as setup.
They are not a claim about total end-to-end CI speedup. The preliminary study
runs on one Windows workstation; timings require replication on CI hardware.

No software change can establish detection quality from an all-passing sample.
More natural failing commits and larger, independently held-out repositories are
required before claiming reliable generalisation. Optional GNN results remain
excluded until a validated trained artifact and independent evaluation exist.

See [DEMO.md](DEMO.md), [VIVA.md](VIVA.md) and [PROJECT_GUIDE.md](PROJECT_GUIDE.md)
for the demonstration, technical discussion and component responsibilities.

## Completed verification and evidence

The complete list above contains 19 confirmed implementation issues and their
corrections. The corrected three-repository study, including all attempted
measurements and model metrics, is published in
[evaluation/study/RESULTS.md](evaluation/study/RESULTS.md). Its portable protocol
records the exact implementation, model identities, evidence identities and
training/calibration provenance. Local raw reports remain under
`output/evaluation/final-study-v3`; earlier attempts are diagnostic only.

The implementation used for these measurements is `ddb8939c71f799ad4be6e39685a34e38908eca80`.
See its [GitHub Actions verification](https://github.com/rishicr070-cell/ChangeGuard/actions/runs/46116926608)
for the Windows/Linux Python matrix, package, quality, browser, action integration
and actual Docker build/execution checks. The consumer action template is pinned
separately to a validated implementation; its revision need not be the original
measurement revision.

Implementation corrections do not resolve the remaining research limitations:
three all-passing target commits cannot establish failure recall, the annotated
classification benchmark remains weak, and optional GNN superiority has not been
demonstrated. More independent real failing commits are needed for those claims.
