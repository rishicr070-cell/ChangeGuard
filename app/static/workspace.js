/* ChangeGuard workspace. No build step, third-party CDN, or client-side secrets. */
"use strict";
const $ = (s, root = document) => root.querySelector(s);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const icons = {
  overview:
    '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  planner:
    '<path d="M9 5h11M9 12h11M9 19h11M3 5l1 1 2-2M3 12l1 1 2-2M3 19l1 1 2-2"/>',
  execution: '<path d="m9 5 11 7-11 7z"/><path d="M4 5v14"/>',
  models: '<path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 17l9 5 9-5"/>',
  reports: '<path d="M14 3H5v18h14V8zM14 3v5h5M8 12h8M8 16h6"/>',
  repo: '<path d="M5 4h14v17H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zM5 17h14M8 7v6M11 7h4"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  branch:
    '<circle cx="6" cy="5" r="2"/><circle cx="18" cy="6" r="2"/><circle cx="6" cy="19" r="2"/><path d="M6 7v10M6 13c7 0 12-1 12-5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  shield:
    '<path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6z"/><path d="m8 12 3 3 5-6"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  warning: '<path d="m12 3 10 18H2zM12 9v4M12 17h.01"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
  code: '<path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>',
  search: '<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6"/>',
  refresh: '<path d="M20 8a8 8 0 1 0 0 9M20 3v5h-5"/>',
  chart: '<path d="M4 3v18h17M8 15l4-5 4 3 5-7"/>',
  bolt: '<path d="m13 2-9 12h7l-1 8 10-13h-7z"/>',
  eye: '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
};
const icon = (name) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[name] || icons.code}</svg>`;
const navItems = [
  ["overview", "Overview"],
  ["planner", "Test planner"],
  ["execution", "Execution"],
  ["models", "Model lab"],
  ["reports", "Reports & activity"],
];
let persisted = {};
try {
  persisted = JSON.parse(
    localStorage.getItem("changeguard.workspace.v1") || "{}",
  );
} catch (_) {
  /* storage is optional */
}
const state = {
  catalog: { repositories: [], models: [], datasets: [], dataset_summary: {} },
  jobs: [],
  reports: [],
  active: null,
  analysis: null,
  plan: null,
  execution: null,
  evidence: null,
  evaluation: null,
  loading: true,
  page: "overview",
  config: {
    repo: "",
    commit: "HEAD",
    budget_seconds: 120,
    strategy: "hybrid",
    model_dir: "",
    model_name: "",
    dataset_path: "",
    coverage_path: "",
    outcomes_path: "",
    top_k: 10,
    min_risk: 0.05,
    unknown_duration_seconds: 10,
    allow_cold_start: false,
    compare_full: false,
    python_mode: "isolated",
    install_command: "-m pip install -e . pytest",
    test_command: "-m pytest",
    setup_timeout: 300,
    full_timeout: 600,
    history_limit: 4,
    calibration_method: "platt",
    ...(persisted.config || {}),
  },
};
let pollTimer,
  toastTimer,
  submissionPending = false;
const terminal = (s) => !["queued", "running", "cancelling"].includes(s);
const revisionOf = (value) => String(value || "").trim() || "HEAD";
const num = (v, digits = 0) =>
  Number.isFinite(Number(v)) && v !== null && v !== ""
    ? Number(v).toLocaleString(undefined, { maximumFractionDigits: digits })
    : "—";
const pct = (v) => (v == null ? "Not measured" : `${num(v * 100, 1)}%`);
const secs = (v) => (v == null ? "—" : `${num(v, v < 10 ? 2 : 1)}s`);
const pretty = (s) =>
  String(s || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
const nameOf = (repo) =>
  String(repo || "")
    .replace(/[\\/]$/, "")
    .split(/[\\/]/)
    .pop()
    .replace(/\.git$/, "");
const stamp = (value) =>
  value
    ? new Date(value).toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "—";
const artifact = (job, name) =>
  `/api/jobs/${encodeURIComponent(job.id)}/files/${encodeURIComponent(name)}`;
function persist() {
  try {
    localStorage.setItem(
      "changeguard.workspace.v1",
      JSON.stringify({
        config: state.config,
        analysisId: state.analysis?.id,
        planId: state.plan?.id,
        executionId: state.execution?.id,
        activeId: state.active?.id,
      }),
    );
  } catch (_) {}
}
function toast(message, error = false) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("error", error);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 6500);
}
async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch (_) {
    throw new Error("The server returned an unreadable response.");
  }
  if (!response.ok) {
    let detail = data.detail;
    const error = new Error(
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail
              .map((x) => `${x.loc?.slice(1).join(".")}: ${x.msg}`)
              .join("; ")
          : `Request failed (${response.status})`,
    );
    error.status = response.status;
    throw error;
  }
  return data;
}
const tag = (text, style = "") =>
  `<span class="tag ${style}">${esc(text)}</span>`;
function statusTag(job) {
  const style =
    {
      completed: "good",
      failed: "bad",
      cancelled: "warn",
      partial: "warn",
      interrupted: "warn",
    }[job.status] || "";
  return tag(pretty(job.status), style);
}
function metric(label, value, note = "", glyph = "chart") {
  return `<div class="metric"><div class="metric-label">${esc(label)}${icon(glyph)}</div><div class="metric-value">${esc(value)}</div><div class="metric-foot">${esc(note)}</div></div>`;
}
function heading(title, description, actions = "") {
  return `<div class="page-heading"><div><span class="eyebrow">ENGINEERING WORKSPACE</span><h1>${title}</h1><p>${description}</p></div>${actions ? `<div class="heading-action">${actions}</div>` : ""}</div>`;
}
const button = (text, action, glyph = "arrow", cls = "") =>
  `<button class="btn ${cls}" data-action="${action}">${icon(glyph)}${text}</button>`;
const field = (label, key, type = "text", note = "") =>
  `<label class="field"><span>${label}</span><input type="${type}" data-config="${key}" value="${esc(state.config[key])}" ${type === "number" ? 'min="0" step="any"' : ""}>${note ? `<small>${note}</small>` : ""}</label>`;
function selectField(label, key, options, note = "") {
  return `<label class="field"><span>${label}</span><select data-config="${key}">${options.map(([value, text]) => `<option value="${esc(value)}" ${String(state.config[key]) === String(value) ? "selected" : ""}>${esc(text)}</option>`).join("")}</select>${note ? `<small>${note}</small>` : ""}</label>`;
}
function checkField(label, key, note = "") {
  return `<label class="check-field"><input type="checkbox" data-config="${key}" ${state.config[key] ? "checked" : ""}><span>${label}${note ? `<small>${note}</small>` : ""}</span></label>`;
}
const empty = (title, description, glyph = "planner") =>
  `<div class="empty">${icon(glyph)}<strong>${title}</strong><p>${description}</p></div>`;
function notice(messages, style = "") {
  if (!messages?.length) return "";
  return `<div class="notice ${style}">${icon(style === "info" ? "shield" : "warning")}<div>${messages.map(esc).join("<br>")}</div></div>`;
}
function fresh(job) {
  return (
    job?.status === "completed" &&
    job.context?.requested_repo === state.config.repo.trim() &&
    job.context?.requested_commit === revisionOf(state.config.commit)
  );
}
function sameSettings(job) {
  return (
    fresh(job) &&
    [
      "budget_seconds",
      "strategy",
      "model_dir",
      "model_name",
      "dataset_path",
      "coverage_path",
      "outcomes_path",
      "top_k",
      "min_risk",
      "unknown_duration_seconds",
      "allow_cold_start",
    ].every((k) => String(job.config[k]) === String(state.config[k]))
  );
}
function context(job) {
  const actual = job?.context;
  return `<div class="context-strip">${icon("branch")}<span class="repo-name" title="${esc(actual?.repo || state.config.repo)}">${esc(nameOf(actual?.requested_repo || state.config.repo) || "No repository selected")}</span><code>${esc(actual?.commit_sha?.slice(0, 10) || state.config.commit)}</code>${tag(actual ? "Pinned commit" : "Choose a repository", actual ? "good" : "")}</div>`;
}
function progress() {
  const job = state.active;
  if (!job || terminal(job.status)) return "";
  const elapsed = Math.max(
    0,
    (Date.now() - Date.parse(job.started_at || job.created_at)) / 1000,
  );
  return `<section class="progress-panel" aria-live="polite"><div class="progress-title"><div><strong><span class="spin"></span>${esc(job.stage)}</strong><small>${esc(pretty(job.action))} · ${secs(elapsed)} elapsed, including preparation · ${esc(job.id.slice(0, 8))}</small></div><button class="btn small danger" data-action="cancel" ${job.status === "cancelling" ? "disabled" : ""}>${job.status === "cancelling" ? "Stopping…" : "Cancel job"}</button></div><div class="progress-line"><i></i></div><details style="margin-top:16px"><summary>Live engine log</summary><pre class="logs" id="live-log">${esc(job.log || "Waiting for the engine…")}</pre></details></section>`;
}
function activity(rows = state.jobs.slice(0, 4)) {
  return rows.length
    ? `<div class="recent-list">${rows.map((job) => `<div class="job-row"><span class="repo-icon">${icon({ analyse: "repo", recommend: "planner", execute: "execution", train: "models", evaluate: "chart", collect: "code" }[job.action])}</span><div class="job-info"><strong>${esc(pretty(job.action))} · ${esc(nameOf(job.context?.requested_repo || job.config?.repo) || "Model lab")}</strong><small>${esc(job.stage)} · ${esc(job.context?.commit_sha?.slice(0, 8) || job.config?.commit || "Dataset evaluation")}</small></div><time>${stamp(job.created_at)}</time>${statusTag(job)}<button class="icon-button" data-job="${esc(job.id)}" aria-label="Open ${esc(pretty(job.action))} job">↗</button></div>`).join("")}</div>`
    : empty(
        "Your workspace starts here",
        "Analyse a repository to create your first activity.",
        "clock",
      );
}
function overview() {
  const s = state.catalog.dataset_summary;
  const a = fresh(state.analysis) ? state.analysis.result.analysis : null;
  return `${heading("Your change, in focus.", "Understand the impact. Build a plan. Test with intention.", button("Refresh workspace", "refresh", "refresh"))}${progress()}
 <section class="hero"><div><span class="eyebrow">SMALLER RUNS. CLEARER DECISIONS.</span><h2>A little change.<br>A smarter test run.</h2><p>Trace the impact of your code and put your test budget where it matters.</p></div><div class="hero-art" aria-hidden="true"><div class="orbit two"></div><div class="orbit"></div><div class="orbit three"></div><div class="art-core">${icon("shield")}</div><span class="art-chip a">${icon("branch")} Change detected</span><span class="art-chip b">${icon("check")} Plan with evidence</span><span class="orbit-node"></span></div></section>
 <div class="metrics">${metric("Repository library", num(state.catalog.repositories.length), "Available locally", "repo")}${metric("Labelled examples", num(s.row_count), "Real SWE-bench supervision", "models")}${metric("Training repositories", num(s.repository_count), "Scope of current dataset", "branch")}${metric("Completed jobs", num(state.jobs.filter((j) => j.status === "completed").length), "In this workspace", "check")}</div>
 <div class="grid-main"><section class="panel"><div class="panel-head"><div><h2>Start with a repository</h2><p>A public GitHub URL or a local Git repository.</p></div><span class="icon-frame">${icon("repo")}</span></div><div class="panel-body"><label class="field"><span>Repository</span><div class="input-wrap">${icon("repo")}<input id="repository-input" type="text" data-config="repo" placeholder="https://github.com/owner/repository" value="${esc(state.config.repo)}" autocomplete="off" spellcheck="false"></div><small>Static analysis reads code. Tests run only when you start execution or evidence collection.</small></label><div class="field-row">${field("Commit or branch", "commit")}${field("Test budget (seconds)", "budget_seconds", "number")}</div><label class="field"><span>Quick budget</span><div class="budget-options">${[60, 120, 300, 600].map((n) => `<button data-budget="${n}" class="${Number(state.config.budget_seconds) === n ? "active" : ""}">${n < 60 ? n + "s" : n / 60 + " min"}</button>`).join("")}</div></label><div class="form-bottom"><span>Commit-aware analysis<br>with explainable test selection</span>${button("Analyse repository", "analyse", "arrow", "primary")}</div></div></section>
 <section class="panel"><div class="panel-head"><div><h2>A clear path to confidence</h2><p>One connected workflow, end to end.</p></div></div><ol class="steps">${[
   ["Map the change", "Discover code, tests, and dependencies.", !!a],
   [
     "Build a test plan",
     "Prioritise within your time budget.",
     sameSettings(state.plan),
   ],
   [
     "Run with a deadline",
     "Adapt to observed test durations.",
     fresh(state.execution),
   ],
   [
     "Compare the outcome",
     "Measure failures detected and time spent.",
     fresh(state.execution) && !!state.execution?.result.execution?.comparison,
   ],
 ]
   .map(
     ([title, desc, done], i) =>
       `<li class="step ${done ? "done" : ""}"><span class="step-number">${done ? icon("check") : String(i + 1).padStart(2, "0")}</span><div><strong>${title}</strong><p>${desc}</p></div></li>`,
   )
   .join("")}</ol></section></div>
 ${a ? analysisPanel(a, state.analysis.result.change) : ""}<div class="section-title"><h2>Ready in your workspace</h2><a href="#planner" class="text-link">Open test planner ${icon("arrow")}</a></div><div class="repo-grid">${
   state.catalog.repositories
     .slice(0, 3)
     .map(
       (repo, i) =>
         `<button class="repo-card" data-repository="${i}"><div class="repo-card-top"><span class="repo-icon">${icon("repo")}</span><div><strong>${esc(repo.name)}</strong><small>Python repository</small></div></div><div class="repo-card-bottom"><span><span class="live-dot" style="width:4px;height:4px;margin-right:4px"></span> Available locally</span><span>Use repository ↗</span></div></button>`,
     )
     .join("") ||
   `<div class="panel">${empty("No cached repositories yet", "Paste a URL above. Its clone will appear here.", "repo")}</div>`
 }</div><div class="section-title"><h2>Recent activity</h2><a href="#reports" class="text-link">View all activity ${icon("arrow")}</a></div><section class="panel">${activity()}</section>`;
}
function analysisPanel(a, change) {
  const discovery = a.discovery || {};
  const changed = change?.changed_files?.length;
  return `<section class="panel" style="margin-bottom:24px"><div class="panel-head"><div><h2>Repository mapped</h2><p>${esc(a.commit?.message?.split("\n")[0] || "Commit analysis")} · ${esc(a.commit?.sha?.slice(0, 10))}</p></div>${tag("Analysis complete", "good")}</div><div class="panel-body"><div class="analysis-stats"><div><strong>${num(discovery.source_file_count)}</strong><small>Source files</small></div><div><strong>${num(discovery.test_file_count)}</strong><small>Test files</small></div><div><strong>${changed == null ? "—" : num(changed)}</strong><small>Changed files</small></div></div><div class="button-row"><a class="btn primary" href="#planner">${icon("planner")}Build your test plan</a><button class="btn" data-action="inspect-analysis">${icon("eye")}Inspect change map</button><a class="btn" href="${artifact(state.analysis, "analysis.json")}">${icon("download")}JSON</a></div></div></section>`;
}
function planner() {
  const job = state.plan,
    p = job?.result.recommendation;
  const modelOptions = [
    ["", "Automatic model selection"],
    ...state.catalog.models
      .filter((m) => m.directory === state.config.model_dir)
      .map((m) => [m.name, pretty(m.name)]),
  ];
  return `${heading("Every test needs a reason.", "An evidence-based plan, shaped by your change and your budget.")}${progress()}${context(fresh(job) ? job : fresh(state.analysis) ? state.analysis : null)}
 <div class="planner-layout"><section class="panel settings-panel"><div class="panel-head"><div><h2>Plan settings</h2><p>Choose how tests earn their place.</p></div>${icon("planner")}</div><div class="panel-body">${field("Repository", "repo")}${field("Commit or branch", "commit")}${field("Budget · seconds", "budget_seconds", "number")}${selectField(
   "Selection strategy",
   "strategy",
   [
     ["hybrid", "Hybrid · balanced evidence"],
     ["risk_aware", "Risk aware · cautious ranking"],
     ["dependency_only", "Dependency only"],
     ["coverage_only", "Prior coverage"],
     ["history_only", "Historical failures"],
     ["top_k", "Top K by score"],
     ["random", "Random baseline"],
   ],
 )}${selectField("Model artifact", "model_name", modelOptions, "Automatic selection uses artifacts from the model directory below.")}${checkField("Allow ML without sufficient local history", "allow_cold_start", "Optional. Default behaviour uses the dependency fallback when evidence is sparse.")}<details><summary>Evidence & advanced settings</summary>${field("Model directory", "model_dir")}${field("Prior outcomes JSON", "outcomes_path")}${field("Parent coverage JSON", "coverage_path")}${field("Duration dataset CSV (optional)", "dataset_path")}${field("Unknown duration · seconds", "unknown_duration_seconds", "number")}${field("Top K", "top_k", "number")}${field("Minimum risk (risk-aware)", "min_risk", "number")}<button class="btn small" data-action="collect">${icon("code")}Collect repository evidence</button><p class="muted" style="font-size:9px;margin-top:10px">Runs historical tests in isolated environments. Uses execution setup settings.</p></details>${button("Build test plan", "recommend", "bolt", "primary")}</div></section>
 <div class="planner-results">${p ? `${!sameSettings(job) ? notice(["Settings or repository changed. Build a new plan before execution."]) : ""}<div class="metrics">${metric("Tests selected", num(p.selected_tests.length), `${num(p.unselected_count)} files not selected`, "planner")}${metric("Estimated runtime", secs(p.total_estimated_time), "Estimate, before execution", "clock")}${metric("Budget available", secs(p.budget_seconds), "Execution deadline", "shield")}</div>${notice(p.warnings)}<section class="panel"><div class="data-toolbar"><h2>Selected test files <span class="muted">(${p.selected_tests.length})</span></h2><input id="test-filter" type="text" placeholder="Find a test…" aria-label="Filter selected tests"></div><div class="table-scroll"><table><thead><tr><th>TEST FILE</th><th>RELEVANCE</th><th>ESTIMATE</th><th>EVIDENCE</th><th></th></tr></thead><tbody id="test-rows">${testRows(p.selected_tests)}</tbody></table></div>${p.selected_tests.length ? "" : p.unselected_count === 0 ? empty("No pytest-style tests found", "This revision has no discovered test files. Choose a Python repository with tests, or check its test roots and patterns. A larger budget will not help.") : empty("No tests selected", "Review the changed code, available evidence and estimated costs. More time helps only when relevant test candidates exist.")}<div class="table-note">${esc(pretty(p.scoring_mode))} · ${esc(pretty(p.selection_method))}<br>Relevance ranks tests. It is not a measured failure-detection rate.</div></section><div class="button-row" style="margin-top:18px">${p.selected_tests.length ? `<a href="#execution" class="btn primary">${icon("execution")}Review & execute</a>` : `<button class="btn primary" disabled>No executable test plan</button>`}<a href="${artifact(job, "plan.json")}" class="btn">${icon("download")}Download plan</a><button class="btn" data-action="inspect-plan">${icon("eye")}Full evidence</button></div>` : `<section class="panel">${empty("A focused test plan starts here", "Choose your repository and budget, then build a plan. Each selected test will include its relevance, duration source, and supporting evidence.", "planner")}<div class="panel-body"><div class="report-highlight"><h3>Evidence first, prediction second.</h3><p>Static dependencies work immediately. Historical outcomes and coverage add context when available. The interface always shows which scoring mode was used.</p></div><div class="list-key-value"><span>Selection granularity</span><strong>Test file</strong></div><div class="list-key-value"><span>Low-history behaviour</span><strong>Dependency fallback</strong></div><div class="list-key-value"><span>Execution environment</span><strong>Isolated by default</strong></div></div></section>`}</div></div>`;
}
function testRows(tests) {
  return tests
    .map((test) => {
      const index =
        state.plan.result.recommendation.selected_tests.indexOf(test);
      return `<tr><td><span class="test-name" title="${esc(test.test_file)}">${esc(test.test_file)}</span></td><td><span class="score-bar"><span class="score-track"><i style="width:${Math.max(0, Math.min(100, (Number(test.risk_score) || 0) * 100))}%"></i></span>${num(test.risk_score, 3)}</span></td><td>${secs(test.estimated_duration)}</td><td>${tag(test.is_direct_candidate ? "Direct impact" : test.is_indirect_candidate ? "Indirect impact" : "Other evidence", test.is_direct_candidate ? "good" : "")}${test.is_ood ? " " + tag("OOD", "warn") : ""}</td><td><button class="icon-button" data-test="${index}" aria-label="Inspect ${esc(test.test_file)}">↗</button></td></tr>`;
    })
    .join("");
}
function execution() {
  const p = state.plan?.result.recommendation;
  const job = state.execution;
  const report = job?.result.execution;
  const run = report?.selected_run;
  const comparison = report?.comparison;
  const canRun = sameSettings(state.plan) && p?.selected_tests.length;
  return `${heading("From a plan to proof.", "Execute the approved files, then measure what actually happened.")}${progress()}${context(job || state.plan)}${report && state.plan && job.config.plan_job_id !== state.plan.id ? notice(["Showing a previous execution. The controls refer to the latest approved plan."], "info") : ""}${p && !sameSettings(state.plan) ? notice(["The current inputs differ from the saved plan. Rebuild the plan to execute these inputs."]) : ""}
 ${report ? `<div class="metrics">${metric("Selected runtime", secs(run.wall_time_seconds), "Measured · excludes environment setup", "clock")}${metric("Full-suite runtime", secs(report.full_run?.wall_time_seconds), report.full_run ? "Measured comparison run" : "Comparison not requested", "execution")}${metric("Observed failure recall", pct(comparison?.regression_recall), comparison?.comparison_valid ? "Against this full-suite run" : "Needs a valid paired comparison", "shield")}${metric("Actual time saved", comparison?.time_saved_seconds == null ? "Not measured" : secs(comparison.time_saved_seconds), "Selected vs full execution", "chart")}</div>${notice(report.warnings)}${comparison?.missed_regression_failures?.length ? notice([`${comparison.missed_regression_failures.length} full-suite failure(s) were missed by the selected run. Inspect the comparison below.`]) : ""}` : ""}
 <div class="execution-grid"><div><section class="panel"><div class="panel-head"><div><h2>${report ? "Execution timeline" : "Ready when you are"}</h2><p>${report ? "Failures observed as the selected run progressed." : "Review the pinned plan before running repository code."}</p></div>${report ? tag(pretty(run.stop_reason), run.stop_reason === "plan_completed" ? "good" : "warn") : tag("No execution yet")}</div><div class="panel-body">${report ? `${timeline(run.failure_detection_timeline || [])}<div class="timeline-legend"><span><i></i>Detected assertion failures</span><span>Wall-clock seconds</span></div><div class="divider"></div><div class="list-key-value"><span>Completed test cases</span><strong>${num(Object.keys(run.outcomes || {}).length)}</strong></div><div class="list-key-value"><span>Actual failures</span><strong>${num(Object.values(run.outcomes || {}).filter((t) => t.outcome === "failed").length)}</strong></div><div class="list-key-value"><span>Files not started</span><strong>${num(run.unstarted_tests?.length || 0)}</strong></div><div class="list-key-value"><span>Selected environment setup</span><strong>${secs(report.selected_environment?.setup_wall_time_seconds)}</strong></div><div class="list-key-value"><span>Deadline overrun</span><strong>${secs(run.deadline_exceeded_seconds)}</strong></div>` : empty("Run the tests that matter", "The runner enforces an execution deadline and adapts remaining work to observed durations. Environment preparation is measured separately.", "execution")}${report?.comparison ? `<details style="margin-top:18px"><summary>Paired comparison details</summary><div class="list-key-value"><span>Comparison valid</span><strong>${comparison.comparison_valid ? "Yes" : "No · metrics unavailable"}</strong></div><div class="list-key-value"><span>Test reduction</span><strong>${pct(comparison.test_reduction)}</strong></div><div class="list-key-value"><span>Full-suite failures</span><strong>${num(comparison.full_failing_test_count)}</strong></div>${comparison.missed_regression_failures?.length ? `<p class="muted" style="font-size:10px;margin-top:16px">Missed failures</p><ul class="failure-list">${comparison.missed_regression_failures.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}<p class="muted" style="font-size:9px;margin-top:12px">${esc(comparison.metric_note)}</p></details>` : ""}</div></section>
 ${run ? `<section class="panel"><div class="panel-head"><div><h2>File-by-file execution</h2><p>Observed outcomes and actual timings.</p></div></div><div class="table-scroll"><table><thead><tr><th>FILE</th><th>WALL TIME</th><th>RESULT</th><th></th></tr></thead><tbody>${run.executions.map((x, i) => `<tr><td><span class="test-name">${esc(x.test_file)}</span></td><td>${secs(x.wall_time_seconds)}</td><td>${tag(x.timed_out ? "Deadline" : x.exit_code === 0 ? "Passed" : x.exit_code === 1 ? "Failed" : "Infrastructure issue", x.exit_code === 0 ? "good" : x.exit_code === 1 ? "bad" : "warn")}</td><td><button class="icon-button" data-execution="${i}" aria-label="Inspect execution log">↗</button></td></tr>`).join("")}</tbody></table></div></section>` : ""}</div>
 <section class="panel"><div class="panel-head"><div><h2>Execution controls</h2><p>Runs the saved plan at its immutable commit.</p></div><span class="icon-frame">${icon("execution")}</span></div><div class="panel-body"><div class="list-key-value"><span>Approved plan</span><strong>${p ? `${p.selected_tests.length} test file(s)` : "Build a test plan first"}</strong></div><div class="list-key-value"><span>Execution budget</span><strong>${secs(p?.budget_seconds)}</strong></div><div class="list-key-value"><span>Commit</span><strong class="mono">${esc(state.plan?.context?.commit_sha?.slice(0, 12) || "—")}</strong></div>${checkField("Compare against the full test suite", "compare_full", "Runs a separate full suite after selection. This takes additional time outside the selection budget.")}
 <details><summary>Environment & runner settings</summary>${selectField(
   "Python environment",
   "python_mode",
   [
     ["isolated", "Create isolated environment"],
     ["current", "Use current Python (already prepared)"],
   ],
   "Current Python requires the repository dependencies to be installed already.",
 )}${field("Install command (Python arguments)", "install_command")}${field("Test command (Python arguments)", "test_command")}${field("Setup timeout · seconds", "setup_timeout", "number")}${field("Full-suite timeout · seconds", "full_timeout", "number")}${field("Prior outcome durations (JSON)", "outcomes_path")}</details><button class="btn primary full-width" data-action="execute" ${!canRun ? "disabled" : ""}>${icon("execution")}Run approved plan</button><p class="muted" style="font-size:9px;margin:12px 0 0;line-height:1.65">Execution runs code from the selected repository. Choose repositories you trust.</p>${report ? `<div class="divider"></div><div class="button-row"><a class="btn small" href="${artifact(job, "execution.html")}" target="_blank" rel="noopener">${icon("reports")}HTML report</a><a class="btn small" href="${artifact(job, "execution.json")}">${icon("download")}JSON</a></div>` : ""}</div></section></div>`;
}
function timeline(points) {
  if (!points.length)
    return '<div class="empty-chart">No completed test files yet. A deadline may have stopped the run.</div>';
  const maxX = Math.max(1, ...points.map((p) => p.elapsed_seconds)),
    maxY = Math.max(1, ...points.map((p) => p.detected_assertion_failures));
  const xy = (p) => [
    40 + (p.elapsed_seconds / maxX) * 480,
    145 - (p.detected_assertion_failures / maxY) * 112,
  ];
  const coords = [[40, 145], ...points.map(xy)];
  const line = coords.map((p) => p.join(",")).join(" ");
  return `<svg class="chart" viewBox="0 0 550 180" role="img" aria-label="Observed assertion failures over execution time">${[0, 0.5, 1].map((n) => `<path class="grid" d="M40 ${145 - n * 112}H520"/><text x="12" y="${149 - n * 112}">${num(n * maxY, 1)}</text>`).join("")}<path class="area" d="M${coords.map((p) => p.join(" ")).join(" L")} L520 145Z"/><polyline class="line" points="${line}"/>${points
    .map((p) => {
      const [x, y] = xy(p);
      return `<circle class="point" cx="${x}" cy="${y}" r="4"><title>${secs(p.elapsed_seconds)}: ${p.detected_assertion_failures} failures</title></circle>`;
    })
    .join(
      "",
    )}<text x="36" y="168">0s</text><text x="485" y="168">${secs(maxX)}</text></svg>`;
}
function models() {
  const s = state.catalog.dataset_summary;
  const synthetic = Object.keys(s.provenance_counts || {}).some((key) =>
    key.includes("synthetic"),
  );
  const scope = state.catalog.active_training_scope || {};
  const partitionNote =
    scope.base_fit_repositories == null
      ? ""
      : ` ${num(scope.base_fit_repositories)} repositories fit the classifiers; ${num(scope.calibration_repositories)} separate repositories calibrate probabilities.`;
  const latest = state.evaluation;
  const summary =
    latest?.mean_calibrated_metrics_by_model ||
    latest?.calibrated_metrics ||
    latest?.comprehensive_metrics ||
    {};
  const selectedModels = state.catalog.models.filter(
    (m) => m.directory === state.catalog.default_model_dir && m.calibrated,
  );
  return `${heading("Behind every prediction.", "Inspect training scope, calibrated artifacts, and independent evaluation.")}${progress()}<div class="metrics">${metric("Training rows", num(s.row_count), synthetic ? "Validated labels · synthetic bugs included" : "Observed benchmark annotations", "models")}${metric("Benchmark tasks", num(s.task_count), synthetic ? "Natural bugs and validated mutations" : "Usable SWE-bench tasks", "planner")}${metric("Repositories", num(s.repository_count), "Current training scope", "repo")}${metric("Positive examples", num(s.positive_row_count), "Failing test-file examples", "bolt")}</div><div class="model-main"><div><div class="section-title" style="margin-top:0"><h2>Calibrated model library</h2>${tag(`${selectedModels.length} artifacts`)}</div><div class="model-grid">${selectedModels.map((m) => `<div class="model-card"><span class="model-glyph">${icon("models")}</span><div><h3>${esc(pretty(m.name.replace("_calibrated", "")))}</h3>${tag("Calibrated artifact", "good")}<p>${num(m.bytes / 1024, 1)} KB · ${esc(m.directory.split(/[\\/]/).pop())}</p></div></div>`).join("") || empty("No calibrated models found", "Train on a labelled dataset to create model artifacts.", "models")}</div><div class="section-title"><h2>Independent evaluation</h2><button class="text-link" data-action="load-evaluation">Load latest report ${icon("refresh")}</button></div><section class="panel">${
    Object.keys(summary).length
      ? `<div class="data-toolbar"><h2>${latest.folds ? "Held-out repository performance" : "Held-out test performance"}</h2>${tag(latest.folds ? `${latest.evaluated_fold_count || latest.repository_count || "—"} folds` : `${num(latest.row_counts?.test)} test rows`)}</div><div class="table-scroll"><table><thead><tr><th>MODEL</th><th>F1 ↑</th><th>PR AUC ↑</th><th>BRIER ↓</th><th>ECE ↓</th></tr></thead><tbody>${Object.entries(
          summary,
        )
          .map(
            ([name, m]) =>
              `<tr><td>${esc(pretty(name.replace("_calibrated", "")))}</td><td>${num(m.f1, 3)}</td><td>${num(m.pr_auc, 3)}</td><td>${num(m.brier_score, 4)}</td><td>${num(m.ece, 4)}</td></tr>`,
          )
          .join(
            "",
          )}</tbody></table></div><div class="table-note">F1 and PR AUC reflect failure prediction. Brier and ECE reflect probability quality; lower is better. Metrics are loaded from the evaluation report.</div>`
      : empty(
          "Inspect the evidence",
          "Load a saved evaluation or run a new cross-project evaluation.",
          "chart",
        )
  }</section>${latest ? `<div class="button-row" style="margin-top:15px"><button class="btn" data-action="inspect-evaluation">${icon("eye")}Folds, reliability & full metrics</button></div>` : ""}<div class="notice info" style="margin-top:22px">${icon("shield")}<div>Training uses data from ${num(s.repository_count)} repositories.${partitionNote} Generalisation to every GitHub repository is not established. New repositories can use dependency-based selection when local history is insufficient.</div></div></div><section class="panel"><div class="panel-head"><div><h2>Training & evidence</h2><p>Real data in. Reviewable results out.</p></div></div><div class="panel-body">${selectField("Labelled dataset", "dataset_path", [["", "Select a CSV dataset"], ...state.catalog.datasets.map((d) => [d.path, d.name])])}${selectField(
    "Calibration method",
    "calibration_method",
    [
      ["platt", "Platt scaling"],
      ["isotonic", "Isotonic regression"],
    ],
  )}<div class="button-row">${button("Train models", "train", "models", "primary")}${button("Cross-project evaluation", "evaluate", "chart")}</div><p class="muted" style="font-size:9px;margin-top:12px">Training writes calibrated artifacts. Evaluation holds out repositories and may take several minutes.</p><div class="divider"></div><h3>Enrich a repository</h3><p class="muted" style="font-size:10px">Collect historical test outcomes and parent-commit coverage. Successful artifacts are attached to the planner.</p>${field("History commits to collect", "history_limit", "number")}${button("Collect test evidence", "collect", "code")}<p class="muted" style="font-size:9px;margin-top:12px">Uses the repository and execution setup settings currently selected. Collection executes repository tests.</p></div></section></div>`;
}
function reports() {
  return `${heading("Nothing lost in the logs.", "Plans, execution evidence, and evaluations in one place.", button("Refresh reports", "refresh", "refresh"))}${progress()}<section class="panel" style="margin-bottom:26px"><div class="panel-head"><div><h2>Workspace activity</h2><p>Persisted jobs, pinned commits, and downloadable artifacts.</p></div>${tag(`${state.jobs.length} jobs`)}</div>${activity(state.jobs)}</section><div class="section-title"><h2>Saved project reports</h2><span class="muted" style="font-size:10px">Existing CLI and benchmark reports</span></div><div class="report-filters"><input id="report-filter" type="text" aria-label="Search saved reports" placeholder="Search reports…"></div><section class="panel" id="report-list">${reportRows(state.reports)}</section>`;
}
function reportRows(rows) {
  return (
    rows
      .map(
        (r) =>
          `<div class="report-card"><span class="model-glyph">${icon("reports")}</span><div class="report-info"><h3>${esc(r.name)}</h3><p>${num(r.bytes / 1024, 1)} KB · ${stamp(r.modified * 1000)}</p></div><button class="btn small" data-report="${esc(r.name)}">${icon("eye")}Inspect</button></div>`,
      )
      .join("") ||
    empty(
      "No matching reports",
      "New jobs and CLI reports will appear here.",
      "reports",
    )
  );
}
function render() {
  const page = location.hash.slice(1),
    previousPage = state.page;
  const focused = document.activeElement?.dataset.config;
  const selection =
    focused && ["text", "number"].includes(document.activeElement.type)
      ? [
          document.activeElement.selectionStart,
          document.activeElement.selectionEnd,
        ]
      : null;
  const openDetails = [
    ...document.querySelectorAll("#content details[open]"),
  ].map((el) => el.querySelector("summary")?.textContent);
  state.page = navItems.some(([key]) => key === page) ? page : "overview";
  $("#navigation").innerHTML = navItems
    .map(
      ([key, label], i) =>
        `<a href="#${key}" title="${label}" ${state.page === key ? 'class="active" aria-current="page"' : ""}>${icon(key)}<span>${label}</span><span class="nav-key">0${i + 1}</span></a>`,
    )
    .join("");
  $("#breadcrumb").textContent = navItems.find(
    ([key]) => key === state.page,
  )[1];
  $("#content").innerHTML =
    notice(state.catalog.warnings || []) +
    { overview, planner, execution, models, reports }[state.page]();
  document.title = `${$("#breadcrumb").textContent} · ChangeGuard`;
  if (previousPage === state.page) {
    document.querySelectorAll("#content details").forEach((el) => {
      if (openDetails.includes(el.querySelector("summary")?.textContent))
        el.open = true;
    });
    const restore = [...document.querySelectorAll("[data-config]")].find(
      (el) => el.dataset.config === focused,
    );
    if (restore) {
      restore.focus({ preventScroll: true });
      if (selection && restore.type === "text")
        restore.setSelectionRange(...selection);
    }
  }
  if (submissionPending || (state.active && !terminal(state.active.status)))
    document.querySelectorAll("[data-action]").forEach((el) => {
      if (
        [
          "analyse",
          "recommend",
          "execute",
          "collect",
          "train",
          "evaluate",
        ].includes(el.dataset.action)
      )
        el.disabled = true;
    });
}
async function refresh() {
  const [catalog, jobs, reportList] = await Promise.all([
    api("/api/workspace"),
    api("/api/jobs"),
    api("/api/reports"),
  ]);
  state.catalog = catalog;
  state.jobs = jobs;
  state.reports = reportList;
  const migratedDirectory =
    catalog.model_directory_redirects?.[state.config.model_dir];
  if (migratedDirectory) {
    state.config.model_dir = migratedDirectory;
    state.config.model_name = "";
    catalog.warnings = [
      ...(catalog.warnings || []),
      "Updated an obsolete saved model directory to the installed model library. Rebuild any old test plan before execution.",
    ];
  }
  if (!state.config.model_dir)
    state.config.model_dir = catalog.default_model_dir;
  state.loading = false;
  $("#connection-label").textContent = "Engine connected";
  $("#connection-dot").style.background = "#b1d87e";
  persist();
  render();
}
async function acceptJob(job, notify = true) {
  state.active = terminal(job.status) ? null : job;
  if (terminal(job.status)) {
    if (job.result?.analysis && ["analyse", "recommend"].includes(job.action))
      state.analysis = job;
    if (job.result?.recommendation) state.plan = job;
    if (job.result?.execution) state.execution = job;
    if (job.result?.evaluation) state.evaluation = job.result.evaluation;
    if (job.result?.evidence && ["completed", "partial"].includes(job.status)) {
      state.evidence = job;
      if (
        job.context?.requested_repo === state.config.repo.trim() &&
        job.context?.requested_commit === revisionOf(state.config.commit)
      )
        Object.assign(state.config, job.result.evidence);
    }
    if (notify) {
      const message =
        job.status === "completed"
          ? job.action === "execute"
            ? "Execution finished. Review the measured outcomes."
            : `${pretty(job.action)} completed.`
          : `${pretty(job.status)}: ${job.error || job.result?.collection_warnings?.join(" ") || "Review the run details."}`;
      toast(message, ["failed", "interrupted"].includes(job.status));
    }
    state.jobs = await api("/api/jobs");
    if (notify && ["train", "evaluate"].includes(job.action)) await refresh();
  }
  persist();
  render();
}
async function poll(id) {
  clearTimeout(pollTimer);
  try {
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    const details = $("#content details[open]");
    const wasLive = details?.querySelector("#live-log") != null;
    await acceptJob(job);
    if (wasLive) {
      const log = $("#live-log");
      if (log) {
        log.closest("details").open = true;
        log.scrollTop = log.scrollHeight;
      }
    }
    if (!terminal(job.status)) pollTimer = setTimeout(() => poll(id), 1200);
  } catch (error) {
    toast(`Progress connection interrupted: ${error.message}`, true);
    if (error.status === 404) {
      if (state.active?.id === id) state.active = null;
      persist();
      render();
      return;
    }
    pollTimer = setTimeout(() => poll(id), 4000);
  }
}
async function start(action) {
  if (submissionPending || (state.active && !terminal(state.active.status))) {
    toast("A job is already running. Let it finish or cancel it first.");
    return;
  }
  if (
    ["analyse", "recommend", "collect"].includes(action) &&
    !state.config.repo.trim()
  ) {
    toast("Enter a repository URL or local Git path first.", true);
    if (state.page !== "overview") location.hash = "overview";
    else $("#repository-input")?.focus();
    return;
  }
  if (action === "execute" && !sameSettings(state.plan)) {
    toast("Build a plan for the current settings before execution.", true);
    return;
  }
  submissionPending = true;
  render();
  try {
    const body = {
      ...state.config,
      action,
      repo: state.config.repo.trim(),
      commit: revisionOf(state.config.commit),
      plan_job_id: state.plan?.id || "",
    };
    const job = await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.active = job;
    state.jobs.unshift(job);
    if (action === "recommend") location.hash = "planner";
    if (action === "execute") location.hash = "execution";
    persist();
    render();
    poll(job.id);
  } catch (error) {
    toast(error.message, true);
  } finally {
    submissionPending = false;
    render();
  }
}
function modal(title, body) {
  $("#dialog-content").innerHTML = `<h2>${esc(title)}</h2>${body}`;
  $("#detail-dialog").showModal();
}
function jsonDetails(data, open = false) {
  return `<details ${open ? "open" : ""}><summary>Structured JSON evidence</summary><pre class="raw-data">${esc(JSON.stringify(data, null, 2))}</pre></details>`;
}
function inspectTest(index) {
  const test = state.plan.result.recommendation.selected_tests[index];
  if (!test) return;
  const explanation = (
    state.plan.result.recommendation.explanations || []
  ).find?.((x) => x.test === test.test_file);
  modal(
    test.test_file,
    `<div class="metrics" style="grid-template-columns:repeat(2,1fr)">${metric("Relevance score", num(test.risk_score, 3), "For ranking, not observed recall", "chart")}${metric("Estimated duration", secs(test.estimated_duration), test.duration_source, "clock")}</div>${notice(test.low_history_warning ? ["Limited local history. Review the scoring mode and fallback."] : [])}${notice(test.is_ood ? ["Outside the training distribution. Treat ML evidence cautiously."] : [])}<div class="list-key-value"><span>Scoring mode</span><strong>${esc(pretty(test.scoring_mode))}</strong></div><div class="list-key-value"><span>Predicted failure probability</span><strong>${test.predicted_failure_probability == null ? "Unavailable" : pct(test.predicted_failure_probability)}</strong></div><div class="list-key-value"><span>Probability calibrated</span><strong>${test.calibrated ? "Yes" : "No"}</strong></div><div class="list-key-value"><span>Dependency distance</span><strong>${esc(test.dependency_distance ?? "Unavailable")}</strong></div><p style="margin-top:20px">${(test.explanation || []).map(esc).join("<br>")}</p>${jsonDetails(explanation || test)}`,
  );
}
async function inspectJob(id) {
  const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
  if (!terminal(job.status)) {
    state.active = job;
    poll(id);
    return;
  }
  const links = [];
  for (const [key, name] of [
    ["analysis", "analysis.json"],
    ["recommendation", "plan.json"],
    ["execution", "execution.json"],
    ["evaluation", "evaluation.json"],
  ])
    if (job.result?.[key])
      links.push(
        `<a class="btn small" href="${artifact(job, name)}">${icon("download")}${pretty(key)}</a>`,
      );
  if (job.action === "collect") {
    for (const name of [
      "outcomes.json",
      "outcomes.summary.json",
      "coverage.json",
    ]) {
      if (
        name === "outcomes.summary.json" ||
        job.result?.evidence?.[
          name === "outcomes.json" ? "outcomes_path" : "coverage_path"
        ]
      )
        links.push(
          `<a class="btn small" href="${artifact(job, name)}">${icon("download")}${name}</a>`,
        );
    }
  }
  modal(
    `${pretty(job.action)} · ${pretty(job.status)}`,
    `${job.error ? notice([job.error]) : ""}${job.result?.collection_warnings ? notice(job.result.collection_warnings) : ""}<p>${esc(job.context?.requested_repo || job.config.repo || job.config.dataset_path || "")}<br><span class="mono">${esc(job.context?.commit_sha || "")}</span></p><div class="button-row">${links.join("")}<button class="btn small" data-restore-job="${job.id}">${icon("refresh")}Open in workspace</button></div><details open style="margin-top:20px"><summary>Engine log</summary><pre class="logs">${esc(job.log || "No log output saved.")}</pre></details>${jsonDetails(job)}`,
  );
}
function evaluationDetails(report) {
  const folds = report.folds || [];
  const first = folds.find((f) => f.calibrated_metrics);
  let curve = "";
  if (first) {
    const [model, m] = Object.entries(first.calibrated_metrics)[0] || [];
    const d = m?.reliability_diagram;
    const cohort =
      first.held_out_repository ||
      `${first.test_repositories?.length || 0} held-out repositories`;
    if (d) {
      curve = `<p>Reliability example · ${esc(cohort)} · ${esc(pretty(model))}. Only populated bins are shown.</p><svg class="chart" viewBox="0 0 550 180" role="img" aria-label="Held-out reliability plot"><path class="grid" d="M40 145H520M40 145V15M40 145L520 15"/>${d.bin_counts.map((count, i) => (count > 0 ? `<circle class="point" cx="${40 + d.bin_confidences[i] * 480}" cy="${145 - d.bin_accuracies[i] * 130}" r="5"><title>${count} examples, predicted ${pct(d.bin_confidences[i])}, observed ${pct(d.bin_accuracies[i])}</title></circle>` : "")).join("")}<text x="40" y="168">0 · predicted probability</text><text x="510" y="168">1</text></svg>`;
    }
  }
  modal(
    "Evaluation evidence",
    `${notice(report.limitations || [])}${curve}${jsonDetails(report, true)}`,
  );
}
async function loadEvaluation() {
  const preferred =
    state.reports.find(
      (r) => r.name === state.catalog.default_evaluation_report,
    ) ||
    state.reports.find(
      (r) => r.name === "calibrated/cross-project-calibrated.json",
    ) ||
    state.reports.find((r) => r.name.endsWith("cross-project-calibrated.json"));
  if (!preferred) {
    toast(
      "No cross-project evaluation report exists yet. Run an evaluation in Model lab.",
    );
    return;
  }
  state.evaluation = await api(
    `/api/report?path=${encodeURIComponent(preferred.name)}`,
  );
  render();
}
function updateConfig(el) {
  if (!el.dataset.config) return;
  state.config[el.dataset.config] =
    el.type === "checkbox"
      ? el.checked
      : el.type === "number"
        ? Number(el.value)
        : el.value.trim();
  persist();
}
document.addEventListener("change", (event) => {
  const el = event.target;
  updateConfig(el);
  if (el.tagName === "SELECT" || el.type === "checkbox") render();
});
document.addEventListener("input", (event) => {
  const el = event.target;
  updateConfig(el);
  if (el.id === "test-filter")
    $("#test-rows").innerHTML = testRows(
      state.plan.result.recommendation.selected_tests.filter((t) =>
        t.test_file.toLowerCase().includes(el.value.toLowerCase()),
      ),
    );
  if (el.id === "report-filter")
    $("#report-list").innerHTML = reportRows(
      state.reports.filter((r) =>
        r.name.toLowerCase().includes(el.value.toLowerCase()),
      ),
    );
  const executeButton = $('[data-action="execute"]');
  if (executeButton)
    executeButton.disabled =
      !sameSettings(state.plan) ||
      !state.plan?.result.recommendation?.selected_tests.length;
});
document.addEventListener("click", async (event) => {
  const el = event.target.closest("button");
  if (!el) return;
  try {
    if (el.dataset.budget) {
      state.config.budget_seconds = Number(el.dataset.budget);
      persist();
      render();
    }
    if (el.dataset.repository) {
      state.config.repo =
        state.catalog.repositories[Number(el.dataset.repository)].path;
      persist();
      render();
      $("#repository-input")?.focus();
      toast("Repository selected. Ready to analyse.");
    }
    if (el.dataset.test) inspectTest(Number(el.dataset.test));
    if (el.dataset.execution) {
      const item =
        state.execution.result.execution.selected_run.executions[
          Number(el.dataset.execution)
        ];
      modal(
        item.test_file,
        `<pre class="logs">${esc(item.log_tail || "No log output.")}</pre>${jsonDetails(item)}`,
      );
    }
    if (el.dataset.job) await inspectJob(el.dataset.job);
    if (el.dataset.restoreJob) {
      const job = await api(`/api/jobs/${el.dataset.restoreJob}`);
      if (job.action === "execute" && job.config.plan_job_id) {
        const plan = await api(`/api/jobs/${job.config.plan_job_id}`);
        await acceptJob(plan, false);
      }
      Object.assign(state.config, job.config);
      await acceptJob(job, false);
      $("#detail-dialog").close();
      location.hash =
        job.action === "execute"
          ? "execution"
          : job.action === "recommend"
            ? "planner"
            : job.action === "analyse"
              ? "overview"
              : "models";
    }
    if (el.dataset.report) {
      const report = await api(
        `/api/report?path=${encodeURIComponent(el.dataset.report)}`,
      );
      modal(el.dataset.report, jsonDetails(report, true));
    }
    const action = el.dataset.action;
    if (
      [
        "analyse",
        "recommend",
        "execute",
        "collect",
        "train",
        "evaluate",
      ].includes(action)
    )
      await start(action);
    if (action === "refresh") await refresh();
    if (action === "cancel" && state.active) {
      await api(`/api/jobs/${state.active.id}/cancel`, { method: "POST" });
      await poll(state.active.id);
    }
    if (action === "inspect-analysis")
      modal(
        "Change & dependency map",
        jsonDetails(state.analysis.result, true),
      );
    if (action === "inspect-plan")
      modal(
        "Test plan evidence",
        jsonDetails(state.plan.result.recommendation, true),
      );
    if (action === "inspect-evaluation") evaluationDetails(state.evaluation);
    if (action === "load-evaluation") await loadEvaluation();
  } catch (error) {
    toast(error.message, true);
  }
});
$("#close-dialog").addEventListener("click", () => $("#detail-dialog").close());
$("#detail-dialog").addEventListener("click", (event) => {
  if (event.target === $("#detail-dialog")) {
    const r = event.target.getBoundingClientRect();
    if (
      event.clientX < r.left ||
      event.clientX > r.right ||
      event.clientY < r.top ||
      event.clientY > r.bottom
    )
      event.target.close();
  }
});
$("#help-button").addEventListener("click", () =>
  modal(
    "Your workflow, connected.",
    `<p>1. In Overview, choose a repository and commit. Analyse it to map the code and tests.</p><p>2. In Test planner, choose a strategy and budget. Build a plan and inspect the evidence for each selected test.</p><p>3. In Execution, run the approved plan. Enable the full-suite comparison to measure observed failure detection and actual time saved.</p><p>4. In Model lab, inspect dataset scope and held-out metrics, collect real evidence, or retrain. Reports & activity keeps the outputs.</p><p>One command starts this interface and its API: <code>python -m app.main</code>.</p>`,
  ),
);
window.addEventListener("hashchange", () => {
  render();
  window.scrollTo(0, 0);
});
async function boot() {
  render();
  try {
    await refresh();
    // Snapshot restored work before a user can submit a new job during startup.
    const restoredActive = state.jobs.find((j) => !terminal(j.status));
    for (const [key, id] of [
      ["analysis", persisted.analysisId],
      ["plan", persisted.planId],
      ["execution", persisted.executionId],
    ])
      if (id)
        try {
          const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
          if (job.status === "completed" || job.result?.execution)
            state[key] = job;
        } catch (_) {}
    await loadEvaluation().catch((error) =>
      toast(`Evaluation report unavailable: ${error.message}`, true),
    );
    if (restoredActive && !state.active && !submissionPending) {
      const restored = await api(`/api/jobs/${restoredActive.id}`);
      if (!state.active && !submissionPending) {
        await acceptJob(restored, false);
        if (!terminal(restored.status)) poll(restored.id);
      }
    }
    render();
  } catch (error) {
    $("#connection-label").textContent = "Engine unavailable";
    $("#connection-dot").style.background = "#c67e68";
    toast(`Cannot connect to workspace: ${error.message}`, true);
  }
}
boot();
