import {defineConfig} from '@playwright/test';

const port = 8015;
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  workers: 1,
  timeout: 45_000,
  expect: {timeout: 10_000},
  reporter: [['list']],
  use: {
    baseURL,
    headless: true,
    viewport: {width: 1440, height: 1000},
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  webServer: {
    command: `cd .. && REUTERS_IR_SECRET=0123456789abcdef0123456789abcdef REUTERS_IR_COOKIE_SECURE=0 .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port ${port}`,
    url: `${baseURL}/health`,
    reuseExistingServer: false,
    timeout: 120_000,
  },
});
