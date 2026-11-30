const { test, expect } = require("@playwright/test");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { execFileSync } = require("node:child_process");
const root = path.resolve(__dirname, "../..");
const screenshots = path.join(root, "output/ui");
let fixture;
test.beforeAll(() => {
  fs.mkdirSync(screenshots, { recursive: true });
  fixture = fs.mkdtempSync(path.join(os.tmpdir(), "changeguard-ui-fixture-"));
  fs.mkdirSync(path.join(fixture, "src"));
  fs.mkdirSync(path.join(fixture, "tests"));
  fs.writeFileSync(path.join(fixture, "src/__init__.py"), "");
  fs.writeFileSync(
    path.join(fixture, "src/maths.py"),
    "def add(a, b):\n    return a + b\n",
  );
  fs.writeFileSync(
    path.join(fixture, "tests/test_maths.py"),
    "from src.maths import add\ndef test_add():\n    assert add(1, 2) == 3\n",
  );
  fs.writeFileSync(
    path.join(fixture, "tests/test_unrelated.py"),
    "def test_intentional_demo_failure():\n    assert 1 == 2\n",
  );
  const git = (...args) =>
    execFileSync("git", args, { cwd: fixture, stdio: "pipe" });
  git("init");
  git("config", "user.email", "ui-fixture@example.com");
  git("config", "user.name", "UI test fixture");
  git("add", ".");
  git("commit", "-m", "initial test fixture");
  fs.writeFileSync(
    path.join(fixture, "src/maths.py"),
    "def add(a, b):\n    return b + a\n",
  );
  git("add", ".");
  git("commit", "-m", "change maths implementation");
});

test("new workspace completes analysis, planning, evidence inspection and measured execution", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  await page.screenshot({
    path: path.join(screenshots, "overview-desktop.png"),
    fullPage: true,
  });
  await page.locator("#repository-input").fill(fixture);
  await page.locator('[data-config="budget_seconds"]').fill("30");
  await page.locator('[data-action="analyse"]').click();
  await expect(
    page.getByRole("heading", { name: "Repository mapped" }),
  ).toBeVisible({ timeout: 40000 });
  await page.locator('nav a[href="#planner"]').click();
  await page
    .locator('[data-config="strategy"]')
    .selectOption("dependency_only");
  await page.locator('[data-action="recommend"]').click();
  await expect(page.locator("#test-rows .test-name")).toHaveText(
    ["tests/test_maths.py"],
    { timeout: 40000 },
  );
  await expect(
    page.getByText("Relevance ranks tests.", { exact: false }),
  ).toBeVisible();
  await page.locator('[data-test="0"]').click();
  await expect(page.locator("#detail-dialog")).toBeVisible();
  await expect(
    page.getByText("Predicted failure probability", { exact: true }),
  ).toBeVisible();
  await page.screenshot({
    path: path.join(screenshots, "evidence-dialog.png"),
    fullPage: true,
  });
  await page.locator("#close-dialog").click();
  await page.screenshot({
    path: path.join(screenshots, "planner-desktop.png"),
    fullPage: true,
  });
  await page.locator("#test-filter").fill("not-a-test");
  await expect(page.locator("#test-rows tr")).toHaveCount(0);
  await page.locator("#test-filter").fill("maths");
  await expect(page.locator("#test-rows tr")).toHaveCount(1);
  await page.locator('nav a[href="#execution"]').click();
  await page
    .getByText("Environment & runner settings", { exact: true })
    .click();
  await page.locator('[data-config="python_mode"]').selectOption("current");
  await page.locator('[data-config="compare_full"]').check();
  await page.locator('[data-action="execute"]').click();
  await expect(
    page.getByRole("heading", { name: "File-by-file execution" }),
  ).toBeVisible({ timeout: 40000 });
  await expect(
    page.getByText("1 full-suite failure(s) were missed", { exact: false }),
  ).toBeVisible();
  await expect(page.getByRole("link", { name: "HTML report" })).toBeVisible();
  await page.screenshot({
    path: path.join(screenshots, "execution-desktop.png"),
    fullPage: true,
  });
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "File-by-file execution" }),
  ).toBeVisible();
  await page.locator('nav a[href="#models"]').click();
  await expect(
    page.getByRole("heading", { name: "Calibrated model library" }),
  ).toBeVisible();
  // A clean source checkout does not contain private/local model artifacts.
  const savedReports = await (await page.request.get("/api/reports")).json();
  if (
    savedReports.some((r) => r.name.endsWith("cross-project-calibrated.json"))
  ) {
    await expect(
      page.getByRole("heading", { name: "Held-out repository performance" }),
    ).toBeVisible();
    await page.locator('[data-action="inspect-evaluation"]').click();
    await expect(
      page.locator(
        '#detail-dialog svg[aria-label="Held-out reliability plot"]',
      ),
    ).toBeVisible();
    await page.locator("#close-dialog").click();
  } else {
    await expect(
      page.getByText("Inspect the evidence", { exact: true }),
    ).toBeVisible();
  }
  await page.screenshot({
    path: path.join(screenshots, "models-desktop.png"),
    fullPage: true,
  });
  await page.locator('nav a[href="#reports"]').click();
  if (savedReports.length) {
    await page.locator("#report-filter").fill(savedReports[0].name);
    await page.locator("#report-list [data-report]").first().click();
    await expect(page.locator("#detail-dialog")).toBeVisible();
  } else {
    await expect(
      page.getByText("No matching reports", { exact: true }),
    ).toBeVisible();
  }
  expect(errors).toEqual([]);
});

test("blank revision means HEAD and filtered evidence keeps the correct file", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  await page.locator("#repository-input").fill(fixture);
  await page.locator('[data-config="commit"]').fill("");
  await page.locator('[data-config="budget_seconds"]').fill("30");
  await page.locator('nav a[href="#planner"]').click();
  await page.locator('[data-config="strategy"]').selectOption("random");
  await page.locator('[data-action="recommend"]').click();
  await expect(page.locator("#test-rows tr")).toHaveCount(2, {
    timeout: 40000,
  });
  const file = await page.locator("#test-rows .test-name").nth(1).textContent();
  await page.locator("#test-filter").fill(file);
  await expect(page.locator("#test-rows tr")).toHaveCount(1);
  await page.locator("#test-rows [data-test]").click();
  await expect(page.locator("#detail-dialog h2")).toHaveText(file);
  await page.locator("#close-dialog").click();
  await page.locator('nav a[href="#execution"]').click();
  await expect(page.locator('[data-action="execute"]')).toBeEnabled();
});

test("deleted jobs stop polling and release submission controls", async ({
  page,
}) => {
  let polls = 0;
  await page.route("**/api/jobs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    await route.fulfill({
      json: {
        id: "gone-review",
        action: "analyse",
        status: "running",
        stage: "Reading repository",
        config: route.request().postDataJSON(),
        result: {},
        created_at: new Date().toISOString(),
      },
    });
  });
  await page.route("**/api/jobs/gone-review", async (route) => {
    polls += 1;
    await route.fulfill({ status: 404, json: { detail: "Job not found" } });
  });
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  await page.locator("#repository-input").fill(fixture);
  await page.locator('[data-action="analyse"]').click();
  await expect(page.locator("#toast")).toContainText("Job not found");
  await expect(page.locator('[data-action="analyse"]')).toBeEnabled();
  await page.waitForTimeout(4300);
  expect(polls).toBe(1);
});

test("documentation repositories explain missing tests and disable execution", async ({
  page,
}) => {
  const repo = fs.mkdtempSync(
    path.join(os.tmpdir(), "changeguard-docs-fixture-"),
  );
  fs.writeFileSync(path.join(repo, "example.py"), "answer = 42\n");
  const git = (...args) =>
    execFileSync("git", args, { cwd: repo, stdio: "pipe" });
  git("init");
  git("config", "user.email", "ui-fixture@example.com");
  git("config", "user.name", "UI fixture");
  git("add", ".");
  git("commit", "-m", "example code");
  fs.writeFileSync(path.join(repo, "README.md"), "Documentation update\n");
  git("add", ".");
  git("commit", "-m", "documentation update");
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  await page.locator("#repository-input").fill(repo);
  await page.locator('nav a[href="#planner"]').click();
  await page.locator('[data-action="recommend"]').click();
  await expect(
    page.getByText("No pytest-style tests found", { exact: true }),
  ).toBeVisible({ timeout: 40000 });
  await expect(
    page.getByText("A larger budget will not help.", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "No executable test plan" }),
  ).toBeDisabled();
  await expect(
    page.getByRole("link", { name: "Review & execute" }),
  ).toHaveCount(0);
});

test("obsolete saved model settings migrate before submitting another plan", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      "changeguard.workspace.v1",
      JSON.stringify({
        config: {
          model_dir: "/old/saved-models",
          model_name: "obsolete-model",
        },
      }),
    ),
  );
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const catalog = await response.json();
    catalog.model_directory_redirects = {
      "/old/saved-models": "/current/models",
    };
    await route.fulfill({ json: catalog });
  });
  await page.goto("/");
  await expect(
    page.getByText("Updated an obsolete saved model directory", {
      exact: false,
    }),
  ).toBeVisible();
  await page.locator('nav a[href="#planner"]').click();
  await expect(page.locator('[data-config="model_dir"]')).toHaveValue(
    "/current/models",
  );
  await expect(page.locator('[data-config="model_name"]')).toHaveValue("");
});

test("all pages fit a mobile viewport and keyboard navigation works", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  for (const name of [
    "overview",
    "planner",
    "execution",
    "models",
    "reports",
  ]) {
    await page.locator(`nav a[href="#${name}"]`).click();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(391);
    if (name === "overview")
      await page.screenshot({
        path: path.join(screenshots, "overview-mobile.png"),
        fullPage: true,
      });
  }
  await page.locator("#help-button").focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#detail-dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("#detail-dialog")).not.toBeVisible();
});

test("invalid repository shows a recoverable error and logs", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#connection-label")).toHaveText(
    "Engine connected",
  );
  await page
    .locator("#repository-input")
    .fill("Z:/does-not-exist-changeguard-ui");
  await page.locator('[data-action="analyse"]').click();
  await expect(page.locator("#toast")).toContainText("Failed:", {
    timeout: 30000,
  });
  await page.locator('nav a[href="#reports"]').click();
  await page.locator("[data-job]").first().click();
  await expect(page.locator("#detail-dialog")).toContainText("does not exist");
});
