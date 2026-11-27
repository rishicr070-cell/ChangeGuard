# ChangeGuard web workspace

The previous Streamlit frontend was removed. The replacement is a new responsive
HTML/CSS/JavaScript application served by FastAPI, with a forest-green navigation
rail, light workspace, lime accents, custom SVG illustrations and charts, and
five connected pages. No previous UI code or layout is reused.

## Run

```powershell
cd "D:\Projects\DebtGraph - AIML"
python -m pip install -e ".[ui]"
python -m app.main
```

Open http://localhost:8501. The same process serves the frontend, API, and job
worker. `--port 8502` selects a different port. No Node build or separate FastAPI
launch is required. Node is used only for optional browser tests.

## Connected workflow

1. **Overview:** enter a public Git URL or local Git path, commit and budget.
   Analyse maps sources, tests, changed files and dependencies without running
   target tests. Locally cached repositories can be selected from cards.
2. **Test planner:** choose one of seven strategies and model settings. Build a
   plan, search its test files, inspect reasons, duration sources, calibration,
   history and distribution warnings. The planner downloads its real JSON output.
   Estimates are labelled as estimates. Relevance is not presented as recall.
3. **Execution:** run the saved plan against its immutable commit. A new plan is
   required when repository, revision or selection inputs change. Isolated setup
   is the default; prepared current Python is an explicit option. Enable a full
   comparison to measure observed failure recall, missed failures and time saved.
   See actual file timings, stop reason, measured setup/overrun, timeline, logs,
   and JSON/HTML downloads. Missing measurements remain unavailable.
4. **Model lab:** inspect real dataset scope, calibrated artifacts and held-out
   metrics. Inspect populated reliability bins and full evaluation evidence. Train
   or evaluate an existing labelled CSV; artifacts go to the configured model
   directory and evaluation reports are saved within the job. Evidence collection
   runs historical tests and parent coverage using the existing collectors.
   Successful evidence paths are attached to the planner. Failures yield partial
   status and logs, rather than an unconditional success message.
5. **Reports & activity:** inspect persisted jobs, restore outputs into the
   workspace, download artifacts and search existing project reports.

## How components talk

`app/static/index.html` loads `workspace.css` and `workspace.js`. The JavaScript
fetches `/api/workspace` for real catalog data and posts validated configurations
to `/api/jobs`. `app/jobs.py` queues a background CLI subprocess, freezes the
resolved commit, saves artifacts under `reports/workspace/<unique-job-id>/`,
and exposes status/logs through polling. The browser renders the actual JSON
result when the job finishes. It never generates mock model scores or timings.

There is one worker, so model writes and collection jobs do not run concurrently.
Cancellation terminates the active subprocess tree. Job metadata and output
survive a server restart; unfinished jobs are marked interrupted. Browser storage
remembers inputs and last outputs, while server-side artifacts remain the source
of truth. The API binds to localhost by default and is intended for local use.

## Source and verification

- Launcher: `app/main.py`; routes: `app/web.py`; jobs: `app/jobs.py`.
- New frontend assets: `app/static/`.
- Existing `app/api.py` is retained for legacy clients; the UI does not need it.
- Python integration: `python -m pytest -q`.
- Browser checks: `cd frontend`, `npm ci`, `npx playwright install chromium`,
  `npm test`. Tests exercise actual analysis → plan → execution → comparison,
  evidence dialogs, restoration, model evaluation, report search, invalid input,
  responsive layout and keyboard dialog access. Fixtures deliberately include a
  missed full-suite assertion failure to verify truthful comparison presentation.
- Screenshots: `output/ui/` (generated locally, not required at runtime).

Browser tests start their own server on port 8514 and persist fixture jobs under
`output/ui/server-jobs/`, keeping them out of the normal workspace history.

Legacy UI-specific tests were replaced with tests of the new interface and job
API. Core analysis, selection, calibration and runner tests remain in place.
Historical phase documents mentioning Streamlit describe the removed frontend;
this document and the README describe the current launch workflow.
