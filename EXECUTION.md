# Adaptive execution and measured evaluation

Implemented explicitly invoked pytest execution. Ordinary analysis/recommendation
does not execute target tests. The command `run-selected` is the execution opt-in.

## Workflow

```powershell
python -m changeguard.cli recommend --repo "C:\path\to\repo" --commit HEAD --budget-seconds 120 --output reports/plan.json
python -m changeguard.cli run-selected --repo "C:\path\to\repo" --commit HEAD --recommendation reports/plan.json --output reports/execution.json
```

To also run the full suite in a separate fresh checkout:

```powershell
python -m changeguard.cli run-selected --repo "C:\path\to\repo" --recommendation reports/plan.json --compare-full --full-timeout 600 --outcomes data/outcomes/repo.json --output reports/comparison.json
```

Outputs are JSON and an HTML summary alongside it. Both selected and full runs
contain actual durations, outcomes, infrastructure errors and process log tails.
CLI exit code 1 means a selected test assertion failed; code 2 means selected-run
infrastructure failed. A completed comparison can report full-suite failures even
when selected tests passed; consult its missed-failure list before treating it as
a successful regression-detection result. Deadline completion is reported in the
JSON stop reason rather than invented as a failed assertion.

## Deadline and adaptive behaviour

- Validate the immutable recommendation SHA against the requested revision.
  Reject stale plans, duplicate files, nonexistent tests and invalid costs.
- Execute historical source in disposable Git worktrees. Default execution
  creates an isolated venv and runs the configured installation command.
- Setup time is measured separately and excluded from the test-execution budget.
- Before execution, collect pytest's active file inventory with the same test
  command and marker options. Report files with no collected cases in
  `excluded_plan_files`; never count them as passed. Collection time is recorded
  under environment preparation, outside the execution budget.
- Derive median and empirical p95 duration from strictly earlier outcomes when
  supplied. Missing samples retain the plan's explicit estimate, not a fabricated
  measurement. Small sample p95 is not a statistically guaranteed upper bound.
- Historical JUnit durations exclude process startup. Planning adds the explicit
  `budget.process_overhead_seconds` allowance (default 1 second per file) to
  historical/coverage case durations. This allowance is an estimate.
- Add a 20% planning margin. During execution, estimate process/collection overhead
  additively from wall time minus JUnit case time. Scale test-body durations using
  case time only; a tiny test's startup cost must not multiply every other test's
  body duration.
- Prioritise directly affected files and risk per conservative cost among the
  remaining approved selected files. Never silently add unapproved tests.
- After each completed file, update the duration slowdown factor. Do not start
  remaining files which no longer fit. `--no-adaptive` preserves static estimates.
- Enforce the remaining wall-clock deadline on every launched pytest process.
  Stop its process tree at timeout. Timed-out execution is incomplete, not an
  invented test failure. Scheduling/termination latency and any deadline overrun
  are explicitly measured; this is an OS process deadline, not a real-time OS.
- Report stop reason, remaining files and a failure-detection-over-time timeline.

## Comparison validity

Full-suite comparison is opt-in and uses another clean worktree/environment.
Observed assertion failures are matched by stable JUnit test IDs. Reports include:

- Regression/failure-detection recall when the completed full suite has failures.
- Detected and missed failing test IDs; no-failure recall is unavailable, not 100%.
- Percentage of executed test cases and test reduction.
- Actual selected/full wall times and time saved, including negative savings.
- Outcome disagreements which may indicate flakiness or order/environment effects.
- Faulty-change detection per comparison; `aggregate_comparisons` calculates
  faulty-change recall across multiple faulty commits.

Incomplete/erroring full runs produce unavailable comparison metrics. Execution
evidence identifies failing tests; proving that the analysed commit introduced
them would additionally require a paired parent-revision failure baseline.

## Environment options

`--install-command` customises dependency setup. `--test-command` starts with
`-m pytest` and may include pytest arguments. `--setup-timeout` bounds each setup
process. A target with no packaging config gets pytest-only installation by default.

`--python "C:\path\to\python.exe"` explicitly reuses an existing interpreter and
skips installation; this is useful for prepared local demos. Reports identify
that the environment is reused rather than an isolated venv.

The web workspace's Execution view invokes the same CLI and runner using a
saved plan. Backend validation prevents stale or incompatible plans from running.
Explicit request changes to revision, budget or selection evidence are rejected
before queueing. Omitted selection fields use the approved plan rather than
silently replacing it with request defaults. Incomplete execution and invalid
full-suite comparisons are marked partial in the workspace.

## Verification

Automated tests exercise actual paired execution, deadlines, stale-plan rejection,
environment isolation and comparison validity. Browser checks exercise the
connected workflow. The synthetic demo deliberately includes an assertion failure;
its missed/detected failures are demonstration evidence. See the current CI and
[published runtime measurements](evaluation/study/RESULTS.md) for scoped evidence.
