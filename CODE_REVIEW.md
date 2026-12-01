# Code and connection review

Reviewed again on 1 December 2026. This document describes the boundaries checked and
confirmed corrections; automated checks do not prove correctness for every
possible repository, environment or input.

## Latest training and execution corrections

- Evaluation no longer inherits a model export directory. Workspace evaluation
  writes reports only. Workspace and default CLI training create fresh candidates;
  explicit attempts to train over active inference artifacts are rejected.
- Expanded training also protects active evaluation evidence, requires a fresh
  export destination, checks dataset hashes/counts/labels/identities and rejects
  invalid fold counts or unknown/duplicate held-out repositories.
- Cached evaluation folds fingerprint the training, estimator and calibration
  code. Cache validation happens before writing a protocol snapshot, so failed
  resumes cannot rewrite the evidence describing an earlier experiment.
- Activation validates exact model families and artifact paths before loading,
  checks all seven probability arrays and repository partitions, and records
  artifact hashes. It switches the active receipt atomically after all checks.
  Validation no longer edits/reserializes model files in place.
- Malformed/incomplete deployment receipts safely fall back. The workspace and
  request defaults read the current deployment rather than retaining a stale
  directory from application import.
- Per-file pytest execution filters collected items to the approved file, even
  when positional paths or pytest configuration request a larger suite. A real
  regression test verifies that an unapproved failing file is not executed.
- Saved executions restore their own plan before displaying controls. Reliability
  charts handle multi-repository folds. Startup snapshots restored work before
  asynchronous loading, preventing a just-submitted job from being polled twice.
  Model lab lists the active deployed calibrated library alongside its training
  scope; a planner override no longer substitutes a different library there.
- The source-data review checked 1,033 imported mutation records. Ten ambiguous
  tasks were removed; the reviewed dataset has 19,409 rows, 1,317 tasks, 100
  repositories and 4,022 positive file labels, with no duplicate training keys.
  Existing doctest/package-initializer failures outside the supported pytest file
  inventory are outside this model's target; no whole-harness recall is claimed.
- All seven conventional model variants were retrained. Five repository-disjoint
  folds cover each of 100 repositories once; final fitting/calibration uses 80/20
  separate repositories. Activation checked all variants on 535 prediction rows.
  Mean F1 remains about 0.48–0.50, with a competitive dependency baseline.
- The importer rejects unresolved failing identities and unexpected patch paths,
  isolates inherited Git environment overrides, fingerprints feature-cache code
  and contents, and verifies cached publisher profile metadata.

## Optional research code

LightGBM ranking now runs without PyTorch. Ranking dataset construction keeps
different mutation tasks at one base commit separate, and ignores unavailable
labels. Ranking evaluation supports LightGBM and singleton groups, evaluates
neural models without dropout, and restores their prior training state. Neural
loss validation and a differentiable zero-pair loss were corrected.

The GNN builder now uses the requested immutable source snapshot and history.
Training passes edge metadata in the expected shape, preserves node types without
incoming messages, links file/test identities and handles singleton outputs.
Missing labels raise errors and undefined ROC-AUC is null rather than a fabricated
zero. These modules remain research helpers, separate from the seven deployed
tabular variants. The optional PyTorch/PyG smoke check is skipped in this local
environment because those packages are absent; full neural training quality is
not established by this review.

## Latest verification

- Complete Python suite: **188 passed, 1 skipped**. The skip is the optional
  PyTorch/PyG neural smoke check. JUnit evidence is saved locally at
  `reports/code-review/python-tests.xml`.
- Complete browser suite: **7 passed**, covering real analysis, planning,
  execution, report inspection, empty repositories, stale settings, missing jobs,
  mobile layout and recoverable errors.
- Repository-wide Ruff, Python compilation, frontend formatting and the existing
  four-module deployment/configuration type-check boundary pass. This is not a
  claim that every module has complete static typing.
- Live workspace restarted and inspected at `http://localhost:8501/#models`;
  it loads the reviewed 100-repository counts and matching held-out metrics.
- Local source-label and dataset audits are saved under `reports/code-review/`.
  The active experiment is `reports/scope-100-reviewed/`, with artifacts in
  `models/scope-100-reviewed/` selected by `models/active-deployment.json`.

Docker and remote GitHub Actions were not rerun during this local review. The
benchmark importer checks provider observations; this review did not execute CI
suites for all 100 training repositories. Public source checkouts do not include
the ignored local datasets, binary models or experiment reports.

## Request and execution paths

| Path | Connection reviewed | Evidence |
|---|---|---|
| Browser bootstrap | Static assets → workspace/job/report catalogs | Browser and workspace API tests |
| Browser actions | JSON body → typed job request → persistent queue | All six job actions exercised |
| Analysis | Repository/revision → immutable source snapshot → graph/change report | Real Git fixtures with future, tracked-dirty and untracked files |
| Planning | Evidence/model options → CLI → validated features → saved plan | Real analysis/recommendation and existing selection tests |
| Execution | Saved plan → request consistency checks → pinned SHA → runner | Actual paired execution and stale-input rejection |
| Collection | UI/API setup options → CLI → worktree/venv → pytest/coverage | Forwarding, setup timeout, argument quoting and label tests |
| Model jobs | Dataset/directory/method → calibrated training or evaluation → report | Both training and evaluation job contracts |
| Direct API | Twelve POST routes → CLI parser/subprocess | Every route's command contract plus real analysis/planning |
| Polling/cancellation | Job status → browser progress and process-tree controls | Deleted-job recovery, cancellation and restart tests |
| Reports/models | Configured roots → inventory/download/read handlers | UTF-8, malformed-file, directory and nested-model cases |
| CI/deployment | Composite action → CLI → runner/report; Docker → same application | Workflow validation and hosted action/container checks |

## Confirmed corrections

- Analysis and change-report commands now read the requested Git snapshot rather
  than using the current checkout's dependency graph. Analysis history is pinned
  to the requested SHA.
- Historical dataset inventories/graphs are reconstructed per revision. The
  builder follows first-parent ancestry so accumulated observations stay on one
  ancestry path, and future/dirty test files cannot contaminate earlier rows.
- Raw coverage-file presence is distinguished from usable, revision-validated
  coverage evidence.
- Coverage installation options are forwarded across the workspace, direct API,
  CLI and collector. Coverage setup subprocesses honor timeouts and stop their
  process trees.
- The direct API runs blocking CLI work in FastAPI worker threads. Request
  timeouts return HTTP 504 after process-tree cleanup; child output is UTF-8.
- Direct model inventory respects configured storage and finds nested bundles.
  Report reads validate files and handle malformed/UTF-8 JSON explicitly.
- Execution requests reject explicit changes to approved revision, budget or
  selection evidence before queueing. Omitted fields retain approved plan
  semantics rather than silently replacing them with request defaults.
- Incomplete execution or invalid reference comparison receives partial job
  status. A completed process is not presented as complete comparison evidence.
- Malformed optional dataset summaries cannot prevent workspace bootstrap;
  warnings are shown. Malformed persisted jobs are skipped or safely restored.
- Progress snapshots read bounded log tails rather than the entire log each poll.
- Deleted jobs stop frontend polling and release submission controls. Blank
  revision input consistently means HEAD throughout submission and freshness checks.
- Historical command parsing preserves quoted arguments. Historical subprocesses
  reuse bounded process-tree execution.
- JUnit skipped/error states are retained. Unknown/skipped/error records cannot
  become passing file-level training labels; runs with setup/teardown errors
  cannot supply training labels.
- Missing CLI input files produce a clear error exit rather than a traceback.

Filtered test detail lookup already retained original indices; it required no
code correction. An explicit browser regression scenario now verifies it.

## Verification

The reviewed implementation is `189f548c8799045084ed02eb43c91c579a7b5c4e`.
Its [hosted verification run](https://github.com/rishicr070-cell/ChangeGuard/actions/runs/46127081852)
passed all nine jobs: 153 Python tests in each Windows/Linux Python 3.10/3.12
configuration, five browser tests, quality, package validation, real action
integration and actual Docker build/runtime checks.

Local syntax checks parsed 63 Python files, all owned JavaScript, six tracked
JSON files and seven YAML files. Workflow syntax and frontend formatting passed.

Python syntax is parsed across the owned source/scripts/tests, including the
standalone research script. JavaScript is checked with Node; Ruff, the scoped
mypy boundary, frontend formatting and workflow syntax are also checked.

The regression suite includes real subprocess/Git workflows, all direct POST
contracts, asynchronous request responsiveness, stale-plan rejection, corrupt
state recovery, historical evidence checks and collection label semantics.
Browser tests exercise analysis → plan → execution/comparison, empty-revision
planning, filtered details, missing jobs, responsive layout and recoverable errors.

All ten saved local model artifacts were loaded with their expected feature
schema and returned finite probabilities in [0, 1] on smoke inputs. This verifies
artifact compatibility, not independent predictive accuracy. Optional neural
research modules are not represented as trained/evaluated production models.

Original measured datasets, fitted artifacts and registered study outputs were
not overwritten or promoted during this review. Older real-outcome pilots should
be recollected/rebuilt before reuse because skipped/error label handling has
changed. Published measurements remain tied to their original source hashes.

See the [CI workflow](https://github.com/rishicr070-cell/ChangeGuard/actions/workflows/ci.yml)
for current platform, package, browser, action and Docker results. The
[published evaluation](evaluation/study/RESULTS.md) documents the separate remaining
model-quality and generalization limitations.
