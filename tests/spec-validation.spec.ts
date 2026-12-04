/**
 * Copyright 2026 The MediaPipe Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { expect, test } from '@playwright/test';
import {
  ENVIRONMENT_ATTACHMENT_NAME,
  OBSERVATION_ATTACHMENT_NAME,
  SPEC_CASE_ANNOTATION_TYPE,
} from './lib/observations-reporter';
import { DEFAULT_ASSETS_DIR, loadOrExportWebCases } from './lib/spec-source';
import { SpecVerifierClient } from './lib/spec-verifier';
import {
  buildEnvironmentInfo,
  describeMissingHardwareGpu,
  runSpecCase,
  SpecBrowserSession,
} from './lib/task-drivers';

const exportedSpec = loadOrExportWebCases();
const assetsDir = process.env.MEDIAPIPE_ASSETS_DIR || DEFAULT_ASSETS_DIR;
const allowUnconfirmedGpu = process.env.MEDIAPIPE_ALLOW_UNCONFIRMED_GPU === '1';
const requireHardwareGpu = process.env.MEDIAPIPE_REQUIRE_HARDWARE_GPU === '1';

test.describe('MediaPipe Shared Spec Validation', () => {
  let session: SpecBrowserSession | null = null;
  let verifier: SpecVerifierClient | null = null;
  let envAttached = false;
  let envInfo: Record<string, string> = {};

  test.beforeAll(async ({}, testInfo) => {
    const baseURL =
      process.env.PLAYWRIGHT_BASE_URL ||
      testInfo.project.use.baseURL ||
      'http://127.0.0.1:5174/mediapipe-samples-web/';
    session = new SpecBrowserSession(baseURL);
    verifier = new SpecVerifierClient();
    const caps = await session.initCapabilities();
    envInfo = buildEnvironmentInfo(caps);
    await testInfo.attach(ENVIRONMENT_ATTACHMENT_NAME, {
      contentType: 'application/json',
      body: Buffer.from(JSON.stringify(envInfo), 'utf8'),
    });
    envAttached = true;

    if (requireHardwareGpu) {
      const missing = describeMissingHardwareGpu(caps.webglRenderer, caps.webgpuAdapter);
      if (missing) {
        throw new Error(`--require-hardware-gpu failed: Chrome did not expose hardware WebGL/WebGPU (${missing})`);
      }
    }
  });

  test.afterAll(async () => {
    await session?.dispose();
    await verifier?.close();
    session = null;
    verifier = null;
  });

  for (const tc of exportedSpec.cases) {
    const tags = [
      tc.largeModel ? '@large' : '@small',
      tc.delegate === 'GPU' ? '@gpu' : '@cpu',
      `@${tc.domain}`,
      `@${tc.task}`,
      `@mode-${tc.mode}`,
    ];
    const title = `${tc.domain}/${tc.task} ${tc.modelId} ${tc.mode} ${tc.delegate} ${tags.join(' ')}`;

    test(
      title,
      { annotation: { type: SPEC_CASE_ANNOTATION_TYPE, description: tc.id } },
      async ({}, testInfo) => {
        const baseMs = tc.largeModel ? 900_000 : 180_000;
        const scale = session ? session.timeoutScaleFor(tc.domain) : 1;
        test.setTimeout(baseMs * Math.max(1, scale));

        if (!envAttached) {
          envAttached = true;
          await testInfo.attach(ENVIRONMENT_ATTACHMENT_NAME, {
            contentType: 'application/json',
            body: Buffer.from(JSON.stringify(envInfo), 'utf8'),
          });
        }

        const { observation } = await runSpecCase(session!, tc, assetsDir);

        await testInfo.attach(OBSERVATION_ATTACHMENT_NAME, {
          contentType: 'application/json',
          body: Buffer.from(JSON.stringify(observation), 'utf8'),
        });

        const judgment = await verifier!.judge(tc.id, observation);
        const accepted = allowUnconfirmedGpu ? ['PASS', 'UNSUPPORTED', 'GPU_UNCONFIRMED'] : ['PASS', 'UNSUPPORTED'];
        expect(
          accepted,
          `[${tc.id}] ${judgment.status} (${judgment.summary}): ${judgment.details}${observation.log ? `\n${observation.log}` : ''}`
        ).toContain(judgment.status);
      }
    );
  }
});
