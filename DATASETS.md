# Datasets, labels and collection

## Labelled benchmark

The current feature corpus contains 22,779 labelled commit/test rows from 294
usable tasks across 12 SWE-bench Lite repositories. It contains 961 positive
rows and 251 tasks retaining both observed classes. Of 300 downloaded tasks,
six produced no usable resolved rows. Unresolvable/ambiguous identifiers are
excluded rather than assigned guessed tests or fabricated outcomes.

Repositories cover web frameworks, scientific software, packaging/tooling and
developer infrastructure: Astropy, Django, Matplotlib, Seaborn, Flask, Requests,
Xarray, Pylint, pytest, scikit-learn, Sphinx and SymPy.

SWE-bench `FAIL_TO_PASS` and `PASS_TO_PASS` annotations supply benchmark
supervision. They are not locally executed arbitrary-commit CI outcomes. The
feature rows retain repository, task, commit, date, test identity, label
availability and label provenance. Unknown outcomes remain unknown.

## Local assets

| Asset | Purpose |
|---|---|
| `data/benchmarks/swe-bench-lite-all.jsonl` | Downloaded source annotations |
| `data/datasets/swe-bench-expanded.csv` | Built feature/label rows |
| `data/datasets/swe-bench-expanded.summary.json` | Build counts and exclusions |
| `data/outcomes/` | Imported or locally collected test outcomes |
| `data/coverage/` | Repository/revision-identified source mappings |
| `data/corpus/python-200.json` | Candidate discovery metadata, not a trained corpus |
| `reports/dataset-audit.json` | Reproducible label/duplicate audit output |

These local assets are excluded from the public source distribution. The
portable [published evaluation](evaluation/study/RESULTS.md) includes measurements,
model metrics and hashes without distributing raw environments or binaries.

## Reproduce benchmark construction

```powershell
python -m changeguard.cli download-swe-bench-lite --limit-per-repository 300 --output data/benchmarks/swe-bench-lite-all.jsonl
python -m changeguard.cli build-swe-bench-dataset --records data/benchmarks/swe-bench-lite-all.jsonl --output data/datasets/swe-bench-expanded.csv
python scripts/audit_dataset.py data/datasets/swe-bench-expanded.csv --output reports/dataset-audit.json
```

Extraction reads historical source from Git objects, caches unchanged AST import
analysis, and can resume completed tasks with input-hash checks. Class/method and
unambiguous bare-function identifiers are normalized to actual test files.

## Real outcomes and coverage

`collect-outcomes` creates isolated historical worktrees/environments, installs
the target dependencies, runs pytest/JUnit collection and records setup failures
separately. Earlier successful results can be reused. Review persistent failures,
external-service requirements and dependency versions before treating data as
usable supervision.

`collect-coverage` observes pytest execution contexts. Coverage must match the
repository and first parent of the prediction target. File-level contexts are
available to controlled study preparation for large parameterized suites. Parent
coverage is prior evidence; target coverage is retrospective evidence.

`build-dataset` joins eligible older outcomes/coverage with static features. One
coverage mapping cannot supply valid prior evidence for every historical commit.
Missing labels must not become zero/failing/passing guesses.

Historical construction follows the first-parent ancestry chain and reads each
revision's source/test inventory and import graph from immutable Git objects.
Tests added later or present only in a dirty working tree cannot appear in older
rows. The summary identifies this history scope explicitly.

## Collection scope

The 200-repository candidate manifest is discovery metadata only. Successful
historical collection from 100–200 diverse repositories remains an evidence goal,
not a completed dataset. `changeguard.corpus` supports bounded resumable batches;
each target may need installation/test command adjustments.

A Requests pilot observed 635 test results on each of three historical revisions;
206 persistent failing test identities were filtered, many involving network or
proxy dependencies. Its small file-level pilot is kept separate and requires
label review before promotion. It is not an extra benchmark repository.

Real runtime evidence currently covers pinned ItsDangerous, Blinker and Packaging
commits with older history and parent source coverage. All target references
passed, so this sample does not establish failure detection.

## Data-quality requirements

- Keep benchmark annotations and actual executed outcomes explicitly distinct.
- Preserve repository/task/commit identity, time and collection commands.
- Keep linked tasks/commits in the same evaluation partition.
- Exclude future/target outcomes from prediction features.
- Treat setup errors/timeouts as infrastructure outcomes, not passing labels.
- Review class imbalance and unresolved identifiers; report exclusions.
- Rerun identical commits to investigate flakiness; persistent failure alone is
  not a measured flaky-test rate.
- Respect the licenses of source repositories, benchmark records and artifacts.

See [MODEL_TRAINING.md](MODEL_TRAINING.md) and [MODEL_QUALITY.md](MODEL_QUALITY.md).
