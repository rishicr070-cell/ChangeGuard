# Code and connection review

Reviewed on 28 November 2026. This document describes the boundaries checked and
confirmed corrections; automated checks do not prove correctness for every
possible repository, environment or input.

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
