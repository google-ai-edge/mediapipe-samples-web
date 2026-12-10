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

import fs from 'node:fs';
import path from 'node:path';
import type { FullConfig, FullResult, Reporter, Suite, TestCase, TestResult } from '@playwright/test/reporter';

export interface SpecObservationRun {
  key: string;
  data: Record<string, any>;
}

export interface SpecObservationEntry {
  id: string;
  runs: SpecObservationRun[];
  error: string | null;
  gpuEvidence: string[];
  outputs?: string[];
  durationSec: number;
  log?: string;
}

export interface ObservationsDocument {
  platform: 'web';
  startedAt: string;
  finishedAt: string;
  environment: Record<string, string>;
  results: SpecObservationEntry[];
}

export const OBSERVATION_ATTACHMENT_NAME = 'mp-observation';
export const ENVIRONMENT_ATTACHMENT_NAME = 'mp-environment';
export const SPEC_CASE_ANNOTATION_TYPE = 'spec-case-id';

function readJsonAttachment(result: TestResult, name: string): any | null {
  const att = result.attachments.find((a) => a.name === name);
  if (!att) return null;
  try {
    if (att.body) return JSON.parse(att.body.toString('utf8'));
    if (att.path && fs.existsSync(att.path)) return JSON.parse(fs.readFileSync(att.path, 'utf8'));
  } catch {
    return null;
  }
  return null;
}

function stripAnsi(text: string): string {
  // eslint-disable-next-line no-control-regex
  return text.replace(/\u001b\[[0-9;]*m/g, '');
}

/**
 * Collects per-case observation JSON attachments from `tests/spec-validation.spec.ts`
 * and writes `observations.json` in the format consumed by `verify_observations.py`
 * from `google-ai-edge/mediapipe-samples`.
 */
export default class ObservationsReporter implements Reporter {
  private startedAt = '';
  private environment: Record<string, string> = {};
  private resultsById = new Map<string, SpecObservationEntry>();
  private beforeAllError: string | null = null;

  printsToStdio() {
    return false;
  }

  onBegin(_config: FullConfig, _suite: Suite) {
    this.startedAt = new Date().toISOString();
    this.environment = {};
    this.resultsById.clear();
    this.beforeAllError = null;
  }

  onTestEnd(test: TestCase, result: TestResult) {
    const env = readJsonAttachment(result, ENVIRONMENT_ATTACHMENT_NAME);
    if (env && typeof env === 'object') {
      this.environment = { ...this.environment, ...env };
    }

    const obs = readJsonAttachment(result, OBSERVATION_ATTACHMENT_NAME) as SpecObservationEntry | null;
    if (obs && obs.id) {
      this.resultsById.set(obs.id, obs);
      return;
    }

    // If a spec test timed out or crashed (including in beforeAll) before
    // attaching its observation, still record its error under its spec case ID
    // so verify_observations.py reports the real failure reason rather than "no result".
    const caseIdAnnotation = test.annotations.find((a) => a.type === SPEC_CASE_ANNOTATION_TYPE);
    const caseId = caseIdAnnotation?.description;
    if (caseId) {
      const rawError = result.error?.message || result.errors?.[0]?.message || '';
      const cleanedError = rawError ? stripAnsi(rawError) : '';
      if (cleanedError && result.status !== 'skipped' && !this.beforeAllError) {
        this.beforeAllError = cleanedError;
      }
      const errorMsg =
        cleanedError ||
        (result.status === 'skipped' && this.beforeAllError ? this.beforeAllError : `Test ${result.status}`);
      this.resultsById.set(caseId, {
        id: caseId,
        runs: [],
        error: errorMsg,
        gpuEvidence: [],
        outputs: [],
        durationSec: Number((result.duration / 1000).toFixed(3)),
      });
    }
  }

  onEnd(_result: FullResult) {
    const envOut = process.env.MEDIAPIPE_OBSERVATIONS_OUT?.trim();
    if (!envOut && this.resultsById.size === 0) return;

    const outPath = path.resolve(envOut || path.join('.cache', 'observations.json'));
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    const doc: ObservationsDocument = {
      platform: 'web',
      startedAt: this.startedAt || new Date().toISOString(),
      finishedAt: new Date().toISOString(),
      environment: this.environment,
      results: [...this.resultsById.values()],
    };
    const tmpPath = `${outPath}.${process.pid}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(doc, null, 2) + '\n', 'utf8');
    fs.renameSync(tmpPath, outPath);
  }
}
