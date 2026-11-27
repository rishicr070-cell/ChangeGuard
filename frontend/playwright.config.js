const { defineConfig } = require("@playwright/test");
module.exports = defineConfig({
  testDir: "./tests",
  timeout: 90000,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8514",
    viewport: { width: 1440, height: 1100 },
    screenshot: "only-on-failure",
  },
  webServer: {
    command: "python -m app.main --port 8514",
    cwd: "..",
    url: "http://127.0.0.1:8514/health",
    reuseExistingServer: false,
    timeout: 30000,
    env: {
      CHANGEGUARD_WORKSPACE_DIR: require("node:path").resolve(
        __dirname,
        "../output/ui/server-jobs",
      ),
    },
  },
  reporter: [["list"]],
  outputDir: "../output/ui/test-results",
});
