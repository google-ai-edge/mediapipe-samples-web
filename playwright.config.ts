import { defineConfig, devices } from '@playwright/test';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const usePreview = process.env.PLAYWRIGHT_USE_PREVIEW === '1';
const port = Number(process.env.PLAYWRIGHT_PREVIEW_PORT || (usePreview ? 4174 : 5174));
const baseURL = process.env.PLAYWRIGHT_BASE_URL || `http://127.0.0.1:${port}/mediapipe-samples-web/`;
const explicitChannel = process.env.PLAYWRIGHT_CHANNEL?.trim() || undefined;

export default defineConfig({
  testDir: './tests',
  globalSetup: path.resolve(__dirname, './tests/global-setup.ts'),
  timeout: 120000,
  fullyParallel: false,
  forbidOnly: !!process.env.CI,
  workers: 1,
  reporter: process.env.MEDIAPIPE_OBSERVATIONS_OUT
    ? [['list'], ['./tests/lib/observations-reporter.ts']]
    : [['list'], ['html', { open: 'never' }], ['./tests/lib/observations-reporter.ts']],
  snapshotPathTemplate: '{testDir}/__snapshots__/{arg}{ext}',
  use: {
    baseURL,
    trace: 'on-first-retry',
  },
  projects: [
    {
      name: 'ui',
      testIgnore: /spec-validation\.spec\.ts/,
      use: {
        ...devices['Desktop Chrome'],
        ...(explicitChannel ? { channel: explicitChannel } : {}),
        headless: true,
        launchOptions: {
          args: [
            '--headless=new',
            '--use-gl=angle',
            '--use-angle=swiftshader',
            '--enable-unsafe-swiftshader',
            '--ignore-gpu-blocklist',
            '--use-fake-ui-for-media-stream',
            '--use-fake-device-for-media-stream',
            '--disable-audio-output',
            '--no-sandbox',
          ],
        },
      },
    },
    {
      name: 'spec-validation',
      testMatch: /spec-validation\.spec\.ts/,
      fullyParallel: false,
      use: {
        ...devices['Desktop Chrome'],
      },
    },
  ],
  webServer: {
    command: usePreview
      ? `npx vite preview --host 127.0.0.1 --port ${port} --strictPort`
      : `node copy-wasm.js && npx vite --host 127.0.0.1 --port ${port} --strictPort`,
    url: baseURL,
    reuseExistingServer: !process.env.CI && !usePreview,
    timeout: 120000,
  },
});
