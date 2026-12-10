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
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { chromium, type BrowserContext, type ConsoleMessage, type Page, type Request, type Response } from '@playwright/test';
import { ensureFakeCameraVideo, fakeMediaLaunchArgs } from './fake-media';
import {
  combineGpuStats,
  formatGpuStats,
  GPU_AUDIT_LOG_PREFIX,
  gpuEvidenceLines,
  hasGpuExecution,
  installGpuAudit,
  parseGpuAuditLog,
  type GpuStats,
} from './gpu-audit';
import type { SpecObservationEntry, SpecObservationRun } from './observations-reporter';
import { DEFAULT_CACHE_DIR, REPO_DIR, type SpecCase } from './spec-source';

/**
 * Maps a platform-neutral spec `modelId` to the `<option value>` used by the
 * web demo's model selector.
 */
export function toWebModelSelectValue(domain: string, task: string, modelId: string): string {
  if (domain === 'retrieval') {
    if (modelId === 'embeddinggemma2_text_vision_440m') {
      return 'https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm';
    }
    if (modelId === 'embeddinggemma2_740m') {
      return 'https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm';
    }
  }
  const exactMap: Record<string, string> = {
    efficientdet_lite0_float32: 'efficientdet_lite0',
    efficientdet_lite2_float32: 'efficientdet_lite2',
    ssd_mobilenet_v2_float32: 'ssd_mobilenet_v2',
    holistic_landmarker: 'holistic_landmarker_lite',
    magic_touch: 'interactive_segmentation',
    embedding_gemma: 'embedding_gemma_v1',
    kokoro_82m_gpu: 'kokoro_82m',
    embeddinggemma2_text_270m: 'embeddinggemma2_270m',
  };
  if (exactMap[modelId]) return exactMap[modelId];
  void task;
  return modelId;
}

const FAKE_AUDIO_OUTPUT_ARG = '--disable-audio-output';

export function useHardwareGpu(): boolean {
  return (process.env.RELEASE_VALIDATION_GPU || 'software').toLowerCase() === 'hardware';
}

export function buildChromeLaunchArgs(extra: string[] = []): string[] {
  return [
    ...(useHardwareGpu() ? [] : ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']),
    '--ignore-gpu-blocklist',
    '--enable-unsafe-webgpu',
    '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream',
    FAKE_AUDIO_OUTPUT_ARG,
    '--no-sandbox',
    ...extra,
  ];
}

export function configuredBrowserChannel(): string | undefined {
  const channel = process.env.PLAYWRIGHT_CHANNEL?.trim();
  return channel ? channel : undefined;
}

export function describeMissingHardwareGpu(webglRenderer: string, webgpuAdapter: string): string | null {
  const webgl = (webglRenderer || '').trim();
  const webgpu = (webgpuAdapter || '').trim();
  const badWebgl = !webgl || /swiftshader|llvmpipe|software|unavailable/i.test(webgl);
  const badWebgpu = !webgpu || /\(software\)|unavailable|error:/i.test(webgpu);
  if (!badWebgl && !badWebgpu) return null;
  return `webglRenderer="${webgl}", webgpuAdapter="${webgpu}"`;
}

export interface BrowserCapabilities {
  browserVersion: string;
  webglRenderer: string;
  webgpuAdapter: string;
  hasWebGL2: boolean;
  hasWebGPU: boolean;
  headless: boolean;
  launchArgs: string[];
  channel?: string;
}

async function launchPersistentWithFallback(
  userDataDir: string,
  options: Parameters<typeof chromium.launchPersistentContext>[1]
): Promise<{ context: BrowserContext; channel?: string }> {
  const explicitChannel = configuredBrowserChannel();
  if (explicitChannel) {
    const context = await chromium.launchPersistentContext(userDataDir, {
      ...options,
      channel: explicitChannel,
    });
    return { context, channel: explicitChannel };
  }
  try {
    const context = await chromium.launchPersistentContext(userDataDir, {
      ...options,
      channel: 'chrome',
    });
    return { context, channel: 'chrome' };
  } catch (err: any) {
    const msg = String(err?.message || err);
    if (!/Executable doesn't exist|Failed to launch|Chromium distribution 'chrome' is not found/i.test(msg)) {
      throw err;
    }
    const { channel: _ignored, ...fallbackOpts } = options || {};
    const context = await chromium.launchPersistentContext(userDataDir, fallbackOpts);
    return { context, channel: undefined };
  }
}

export async function probeChromeCapabilities(userDataDir: string): Promise<BrowserCapabilities> {
  fs.mkdirSync(userDataDir, { recursive: true });
  const candidates: Array<{ headless: boolean; args: string[] }> = [
    { headless: true, args: ['--headless=new', ...buildChromeLaunchArgs()] },
    { headless: true, args: ['--headless=new', ...buildChromeLaunchArgs(['--enable-features=Vulkan'])] },
  ];
  if (process.platform === 'linux' && process.env.DISPLAY) {
    candidates.push({
      headless: false,
      args: [
        '--enable-unsafe-webgpu',
        '--enable-unsafe-swiftshader',
        '--ignore-gpu-blocklist',
        '--enable-features=Vulkan',
        '--use-fake-ui-for-media-stream',
        '--use-fake-device-for-media-stream',
        FAKE_AUDIO_OUTPUT_ARG,
        '--no-sandbox',
      ],
    });
  }

  let bestProbe: BrowserCapabilities | null = null;
  const probeServer = http.createServer((_req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end('<!doctype html><title>capability probe</title>');
  });
  await new Promise<void>((resolve) => probeServer.listen(0, '127.0.0.1', resolve));
  const addr = probeServer.address();
  const probeUrl = `http://127.0.0.1:${typeof addr === 'object' && addr ? addr.port : 0}/`;

  try {
    for (const candidate of candidates) {
      let context: BrowserContext | undefined;
      try {
        const launched = await launchPersistentWithFallback(userDataDir, {
          headless: candidate.headless,
          args: candidate.args,
          permissions: ['camera', 'microphone'],
        });
        context = launched.context;
        const page = context.pages()[0] || (await context.newPage());
        await page.goto(probeUrl);
        const info = await page.evaluate(async () => {
          const canvas = document.createElement('canvas');
          const gl2 = canvas.getContext('webgl2');
          let webglRenderer = 'unavailable';
          if (gl2) {
            const ext = gl2.getExtension('WEBGL_debug_renderer_info');
            webglRenderer = ext
              ? String(gl2.getParameter(ext.UNMASKED_RENDERER_WEBGL))
              : String(gl2.getParameter(gl2.RENDERER));
          }
          let webgpuAdapter = 'unavailable';
          try {
            if ((navigator as any).gpu) {
              const adapter = await (navigator as any).gpu.requestAdapter();
              if (adapter) {
                const aInfo = adapter.info || {};
                webgpuAdapter =
                  [aInfo.vendor, aInfo.architecture, aInfo.description].filter(Boolean).join(' / ') || 'available';
                if (adapter.isFallbackAdapter ?? aInfo.isFallbackAdapter) webgpuAdapter += ' (software)';
              }
            }
          } catch (err: any) {
            webgpuAdapter = `error: ${err?.message || err}`;
          }
          return {
            userAgent: navigator.userAgent,
            webglRenderer,
            webgpuAdapter,
            hasWebGL2: Boolean(gl2),
            hasWebGPU: webgpuAdapter !== 'unavailable' && !webgpuAdapter.startsWith('error:'),
          };
        });
        const versionMatch = info.userAgent.match(/Chrome\/([^\s]+)/);
        const probe: BrowserCapabilities = {
          browserVersion: versionMatch ? `Google Chrome ${versionMatch[1]}` : info.userAgent,
          webglRenderer: info.webglRenderer,
          webgpuAdapter: info.webgpuAdapter,
          hasWebGL2: info.hasWebGL2,
          hasWebGPU: info.hasWebGPU,
          headless: candidate.headless,
          launchArgs: candidate.args,
          channel: launched.channel,
        };
        if (!bestProbe || (probe.hasWebGPU && probe.hasWebGL2 && (!bestProbe.hasWebGPU || !bestProbe.hasWebGL2))) {
          bestProbe = probe;
        }
        if (probe.hasWebGPU && probe.hasWebGL2) break;
      } finally {
        await context?.close().catch(() => {});
      }
    }
  } finally {
    probeServer.close();
  }

  return (
    bestProbe || {
      browserVersion: 'unknown',
      webglRenderer: 'unavailable',
      webgpuAdapter: 'unavailable',
      hasWebGL2: false,
      hasWebGPU: false,
      headless: true,
      launchArgs: candidates[0].args,
    }
  );
}

export function readInstalledMediaPipeVersions(): Record<string, string> {
  const result: Record<string, string> = {};
  const scopeDir = path.join(REPO_DIR, 'node_modules', '@mediapipe');
  if (!fs.existsSync(scopeDir)) return result;
  for (const name of fs.readdirSync(scopeDir).sort()) {
    const pkgPath = path.join(scopeDir, name, 'package.json');
    if (!fs.existsSync(pkgPath)) continue;
    try {
      const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
      if (pkg?.version) result[`@mediapipe/${name}`] = String(pkg.version);
    } catch {
      // ignore
    }
  }
  return result;
}

export function buildEnvironmentInfo(caps: BrowserCapabilities): Record<string, string> {
  const pkgVersions = readInstalledMediaPipeVersions();
  const uniqueVersions = [...new Set(Object.values(pkgVersions))];
  return {
    mediapipeVersion: uniqueVersions.length === 1 ? uniqueVersions[0] : uniqueVersions.join(', ') || 'unknown',
    browserVersion: caps.browserVersion,
    ...(caps.channel ? { browserChannel: caps.channel } : {}),
    webglRenderer: caps.webglRenderer,
    webgpuAdapter: caps.webgpuAdapter,
    gpuMode: useHardwareGpu() ? 'hardware' : 'software',
    platform: `${process.platform} ${process.arch}`,
    ...pkgVersions,
  };
}

function isBenignMediaPipeCppError(text: string): boolean {
  const cleaned = text.trim().replace(/^\[MediaPipe Error\]:\s*/, '');
  return /^(INFO|WARNING|VERBOSE):|^[IW]\d{4}\s/.test(cleaned);
}

function isBenignViteDevError(text: string): boolean {
  return /^\s*\[vite\]\s+failed to connect to websocket/i.test(text);
}

function isExternalConnectionError(text: string, url: string, appOrigin: string): boolean {
  return /^Failed to load resource: net::ERR_/.test(text) && Boolean(url) && !url.startsWith(appOrigin);
}

function isBenignAbortedWasmRequest(url: string, errorText: string, appOrigin: string): boolean {
  if (!url || !url.startsWith(appOrigin) || errorText !== 'net::ERR_ABORTED') return false;
  try {
    const { pathname } = new URL(url);
    return pathname.includes('/wasm/') && pathname.endsWith('.wasm');
  } catch {
    return false;
  }
}

class FatalStatusError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'FatalStatusError';
  }
}

async function readText(page: Page, selector: string): Promise<string> {
  const loc = page.locator(selector).first();
  if ((await loc.count().catch(() => 0)) === 0) return '';
  return ((await loc.textContent({ timeout: 1000 }).catch(() => '')) || '').replace(/\s+/g, ' ').trim();
}

async function readDelegateValue(page: Page, defaultVal: string): Promise<string> {
  const loc = page.locator('#delegate-select');
  if ((await loc.count().catch(() => 0)) === 0) return defaultVal;
  return (await loc.inputValue({ timeout: 500 }).catch(() => defaultVal)) || defaultVal;
}

async function readStatusError(page: Page): Promise<string> {
  return page
    .evaluate(() => {
      const clean = (el: Element | null) => (el?.textContent || '').replace(/\s+/g, ' ').trim();
      const statusEl = document.querySelector('#status-message');
      const status = clean(statusEl);
      if (status && (statusEl?.classList.contains('status-error') || /^(Error|Failed|File Error)\b/i.test(status))) {
        return status;
      }
      for (const el of document.querySelectorAll('#inference-timer-status, .dt-pending-title')) {
        const text = clean(el);
        if (/^(Error|Failed)\b/i.test(text)) {
          return text;
        }
      }
      return '';
    })
    .catch(() => '');
}

async function waitForCondition<T>(
  fn: () => Promise<T | false | null | undefined>,
  {
    timeoutMs = 60000,
    intervalMs = 200,
    description = 'condition',
    page = null,
  }: { timeoutMs?: number; intervalMs?: number; description?: string; page?: Page | null } = {}
): Promise<T> {
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown = null;
  while (Date.now() < deadline) {
    try {
      if (page) {
        const errMsg = await readStatusError(page);
        if (errMsg) {
          throw new FatalStatusError(`Page reported error while waiting for ${description}: ${errMsg}`);
        }
      }
      const value = await fn();
      if (value) return value;
    } catch (err) {
      if (err instanceof FatalStatusError) throw err;
      lastError = err;
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  const tail = lastError instanceof Error ? `: ${lastError.message}` : lastError ? `: ${String(lastError)}` : '';
  throw new Error(`Timed out after ${timeoutMs}ms waiting for ${description}${tail}`);
}

async function readHookSeq(page: Page): Promise<number> {
  return page.evaluate(() => (window as any).__mpTestResults?.seq ?? 0);
}

interface HookRecord {
  seq: number;
  task: string;
  payload?: Record<string, any>;
  error?: string;
}

async function waitForHookResult(
  page: Page,
  task: string,
  {
    afterSeq = 0,
    matches = () => true,
    timeoutMs = 60000,
    description,
  }: {
    afterSeq?: number;
    matches?: (payload: Record<string, any>) => boolean;
    timeoutMs?: number;
    description?: string;
  } = {}
): Promise<HookRecord> {
  const record = await waitForCondition<HookRecord>(
    async () => {
      const rec = (await page.evaluate((t) => (window as any).__mpTestResults?.results?.[t] ?? null, task)) as
        | HookRecord
        | null;
      if (!rec || rec.seq <= afterSeq) return false;
      if (rec.error) return rec;
      return matches(rec.payload || {}) ? rec : false;
    },
    { page, timeoutMs, description: description || `a ${task} result from the app` }
  );
  if (record.error) {
    throw new Error(`${task} hook reported error: ${record.error}`);
  }
  return record;
}

async function readHookHistory(page: Page, task: string): Promise<HookRecord[]> {
  return page.evaluate((t) => (window as any).__mpTestResults?.history?.[t] ?? [], task);
}

async function waitForHookInHistory(
  page: Page,
  task: string,
  {
    afterSeq = 0,
    matches = () => true,
    timeoutMs = 60000,
    description,
  }: {
    afterSeq?: number;
    matches?: (payload: Record<string, any>) => boolean;
    timeoutMs?: number;
    description?: string;
  } = {}
): Promise<HookRecord> {
  const record = await waitForCondition<HookRecord>(
    async () => {
      const history = await readHookHistory(page, task);
      const found = history.filter((rec) => rec.seq > afterSeq && (rec.error || matches(rec.payload || {})));
      return found.length > 0 ? found[found.length - 1] : false;
    },
    { page, timeoutMs, description: description || `a ${task} result from the app` }
  );
  if (record.error) {
    throw new Error(`${task} hook reported error: ${record.error}`);
  }
  return record;
}

const LOADING_STATUS = /^(Downloading|Initializing|Loading|Setting image)\b/i;

interface LoadState {
  overlay: boolean;
  status: string;
  optionState: string;
  loadButtonShown: boolean;
  loadButtonEnabled: boolean;
  cacheHint: string;
}

async function readLoadState(page: Page, selectValue: string | null = null): Promise<LoadState | null> {
  return page
    .evaluate((value) => {
      const shown = (el: HTMLElement | null) => Boolean(el && !el.hidden && el.getClientRects().length > 0);
      const select = document.getElementById('model-selector-container-standard-select') as HTMLSelectElement | null;
      const option = select ? Array.from(select.options).find((o) => o.value === (value ?? select.value)) : null;
      const loadBtn = document.getElementById('model-selector-container-standard-load-btn') as HTMLButtonElement | null;
      const hint = document.querySelector('#model-selector-container .standard-status');
      return {
        overlay: document.querySelector('.viewport')?.classList.contains('loading-model') ?? false,
        status: (document.getElementById('status-message')?.textContent || '').replace(/\s+/g, ' ').trim(),
        optionState: option?.dataset.state || '',
        loadButtonShown: shown(loadBtn),
        loadButtonEnabled: shown(loadBtn) && !loadBtn!.disabled,
        cacheHint: (hint?.textContent || '').trim(),
      };
    }, selectValue)
    .catch(() => null);
}

function isLoadInFlight(state: LoadState): boolean {
  return state.overlay || LOADING_STATUS.test(state.status) || (state.loadButtonShown && !state.loadButtonEnabled);
}

async function waitForNoLoadInFlight(page: Page, timeoutMs: number): Promise<void> {
  await waitForCondition(
    async () => {
      const state = await readLoadState(page);
      return Boolean(state && !isLoadInFlight(state));
    },
    { page, timeoutMs, description: 'the running model load to finish' }
  );
}

async function waitForModelSelectorSettled(page: Page, timeoutMs: number, selectValue: string | null = null) {
  await waitForCondition(
    async () => {
      const state = await readLoadState(page, selectValue);
      if (!state) return false;
      return isLoadInFlight(state) || state.optionState === 'loaded' || !state.loadButtonShown || state.cacheHint !== '';
    },
    { page, timeoutMs, description: 'the model selector to finish its cache lookup' }
  ).catch(() => {});
}

export async function selectDelegateAndLoadModel(
  page: Page,
  targetDelegate: string,
  selectValue: string,
  timeoutMs: number
): Promise<void> {
  const select = page.locator('#model-selector-container-standard-select');
  await select.waitFor({ state: 'visible', timeout: 20000 });
  const loadBtn = page.locator('#model-selector-container-standard-load-btn');

  await waitForModelSelectorSettled(page, Math.min(timeoutMs, 30000));
  await waitForNoLoadInFlight(page, timeoutMs);

  const delegateSelect = page.locator('#delegate-select');
  const applyTargetDelegate = async () => {
    if ((await delegateSelect.count()) === 0 || !(await delegateSelect.isEnabled().catch(() => false))) return;
    const currentDelegate = await delegateSelect.inputValue();
    const alreadyFellBack =
      targetDelegate === 'GPU' && currentDelegate === 'CPU' && Boolean(await readText(page, '#fallback-warning'));
    if (currentDelegate !== targetDelegate && !alreadyFellBack) {
      await delegateSelect.selectOption(targetDelegate);
      await waitForNoLoadInFlight(page, timeoutMs);
    }
  };

  await applyTargetDelegate();

  const currentVal = await select.inputValue();
  if (currentVal !== selectValue) {
    await select.selectOption(selectValue);
    await waitForModelSelectorSettled(page, Math.min(timeoutMs, 30000), selectValue);
    const stateAfterSelect = await readLoadState(page, selectValue);
    if (!stateAfterSelect || !isLoadInFlight(stateAfterSelect)) {
      await applyTargetDelegate();
    }
  }

  await waitForCondition(
    async () => {
      const state = await readLoadState(page, selectValue);
      if (!state || isLoadInFlight(state)) return false;
      if (state.optionState === 'loaded') return true;
      if (state.loadButtonEnabled) await loadBtn.click({ timeout: 2000 }).catch(() => {});
      return false;
    },
    { page, timeoutMs, description: `model ${selectValue} (${targetDelegate}) to finish loading` }
  );

  await applyTargetDelegate();
}

async function setRangeValue(page: Page, selector: string, value: number): Promise<void> {
  const loc = page.locator(selector);
  if ((await loc.count()) === 0) return;
  const current = await loc.inputValue();
  if (Number(current) === value) return;
  await loc.evaluate((el, val) => {
    const input = el as HTMLInputElement;
    input.value = String(val);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

async function ensureVisionReadyForImage(page: Page, timeoutMs: number): Promise<void> {
  await waitForCondition(
    async () => {
      const status = await readText(page, '#status-message');
      const inf = await readText(page, '#inference-time');
      if (/^Done in /i.test(status) && inf && !inf.includes('- ms')) {
        return status;
      }
      return false;
    },
    { page, timeoutMs, description: 'vision image inference Done' }
  );
}

async function enableVisionWebcam(page: Page): Promise<void> {
  await page.click('#view-mode-toggle button[data-value="video"]');
  const webcamBtn = page.locator('#webcamButton');
  await webcamBtn.waitFor({ state: 'visible', timeout: 10000 });
  await waitForCondition(async () => await webcamBtn.isEnabled(), {
    page,
    timeoutMs: 15000,
    description: 'webcam button enabled',
  });
  await webcamBtn.click();
  await waitForCondition(
    async () => {
      const label = await readText(page, '#webcamButton');
      const status = await readText(page, '#status-message');
      return /Disable Webcam/i.test(label) && /Done in|Webcam running/i.test(status);
    },
    { page, timeoutMs: 30000, description: 'webcam stream active & predicting' }
  );
  await page.waitForTimeout(700);
}

async function cleanupWebcamIfActive(page: Page): Promise<void> {
  const label = await readText(page, '#webcamButton');
  if (/Disable Webcam/i.test(label)) {
    await page.click('#webcamButton').catch(() => {});
  }
}

const RECORDING_START_TIMEOUT_MS = 15000;

async function startMicRecording(page: Page) {
  const recBtn = page.locator('#recordButton');
  await waitForCondition(async () => await recBtn.isEnabled(), {
    page,
    timeoutMs: 20000,
    description: 'recordButton enabled',
  });
  await recBtn.click();
  const outcome = await waitForCondition<'recording' | 'failed'>(
    async () => {
      if (await recBtn.evaluate((el) => el.classList.contains('recording'), undefined, { timeout: 1000 })) {
        return 'recording';
      }
      return /^Mic Error\b/i.test(await readText(page, '#status-message')) ? 'failed' : false;
    },
    { timeoutMs: RECORDING_START_TIMEOUT_MS, intervalMs: 100, description: 'the recording to start' }
  ).catch(() => 'timed out');
  if (outcome !== 'recording') {
    const status = await readText(page, '#status-message');
    throw new Error(
      outcome === 'failed'
        ? `The page could not start recording from the microphone (status: "${status}")`
        : `The page did not start recording within ${RECORDING_START_TIMEOUT_MS}ms of pressing Record (status: "${status}")`
    );
  }
  return recBtn;
}

/**
 * Manages a persistent Chrome profile so downloaded large models remain cached
 * across spec cases, relaunching the browser only when fake camera/microphone
 * flags change or when a capture session was already used.
 */
export class SpecBrowserSession {
  readonly userDataDir: string;
  readonly mediaCacheDir: string;
  readonly baseUrl: string;
  readonly appOrigin: string;
  private capabilities: BrowserCapabilities | null = null;
  private context: BrowserContext | null = null;
  private page: Page | null = null;
  private asrHelperPage: Page | null = null;
  private asrHelperReady = false;
  private currentMediaKey: string | null = null;
  private captureUsed = false;

  constructor(baseUrl: string, userDataDir?: string) {
    this.baseUrl = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    this.appOrigin = new URL(this.baseUrl).origin;
    this.userDataDir = path.resolve(
      userDataDir ||
        process.env.MEDIAPIPE_USER_DATA_DIR ||
        path.join(os.tmpdir(), `mp-release-chrome-profile-${process.pid}`)
    );
    this.mediaCacheDir = path.join(DEFAULT_CACHE_DIR, 'fake-media');
  }

  async initCapabilities(): Promise<BrowserCapabilities> {
    if (!this.capabilities) {
      this.capabilities = await probeChromeCapabilities(this.userDataDir);
    }
    return this.capabilities;
  }

  timeoutScaleFor(domain: string): number {
    const envScale = Number(process.env.RELEASE_VALIDATION_TIMEOUT_SCALE);
    if (envScale > 0) return envScale;
    const softwareWebGpu = /\(software\)/.test(this.capabilities?.webgpuAdapter || '');
    const softwareWebGl = /swiftshader|llvmpipe|software/i.test(this.capabilities?.webglRenderer || '');
    const usesWebGpu = domain === 'retrieval' || domain === 'decision';
    return usesWebGpu ? (softwareWebGpu ? 6 : 1) : softwareWebGl ? 3 : 1;
  }

  async ensurePageForMedia(
    media: { video?: string | null; audio?: string | null },
    usesCapture: boolean
  ): Promise<Page> {
    const caps = await this.initCapabilities();
    const mediaKey = JSON.stringify({ video: media.video || null, audio: media.audio || null });
    const needRelaunch = !this.context || !this.page || mediaKey !== this.currentMediaKey || (usesCapture && this.captureUsed);

    if (needRelaunch) {
      await this.closeContext();
      const launched = await launchPersistentWithFallback(this.userDataDir, {
        headless: caps.headless,
        args: [...caps.launchArgs, ...fakeMediaLaunchArgs(media)],
        permissions: ['camera', 'microphone'],
        viewport: { width: 1440, height: 960 },
      });
      this.context = launched.context;
      await this.context.route('**/favicon.ico', (route) => route.fulfill({ status: 204, body: '' }));
      await installGpuAudit(this.context);
      this.page = this.context.pages()[0] || (await this.context.newPage());
      this.currentMediaKey = mediaKey;
      this.captureUsed = false;
    }

    if (usesCapture) {
      this.captureUsed = true;
    }
    return this.page!;
  }

  async ensureY4m(imagePath: string): Promise<string> {
    return ensureFakeCameraVideo(imagePath, this.mediaCacheDir, this.page ?? undefined);
  }

  /**
   * Transcribes synthesized TTS WAV bytes on a dedicated helper tab running
   * Parakeet on CPU so TTS GPU audit statistics are never contaminated and the
   * Parakeet model stays warm across all TTS cases.
   */
  async transcribeWavOnCpu(wavBytes: Buffer, timeoutMs: number): Promise<string> {
    if (!this.context) throw new Error('Browser context is not open');
    if (!this.asrHelperPage || this.asrHelperPage.isClosed()) {
      this.asrHelperPage = await this.context.newPage();
      this.asrHelperReady = false;
    }
    const helper = this.asrHelperPage;
    if (!this.asrHelperReady) {
      await helper.goto(`${this.baseUrl}#/audio/audio_transcriber`, { waitUntil: 'domcontentloaded' });
      await helper.locator('h2:has-text("Audio Transcriber")').first().waitFor({ state: 'visible', timeout: 20000 });
      await selectDelegateAndLoadModel(helper, 'CPU', 'parakeet_tdt_v3', Math.max(timeoutMs, 600000));
      await helper.click('#view-mode-toggle button[data-value="file"]');
      this.asrHelperReady = true;
    }

    await helper.setInputFiles('#audio-upload', {
      name: 'speech.wav',
      mimeType: 'audio/wav',
      buffer: wavBytes,
    });
    const runBtn = helper.locator('#run-file-transcription');
    await waitForCondition(async () => await runBtn.isEnabled(), {
      page: helper,
      timeoutMs: 15000,
      description: 'helper run-file-transcription enabled',
    });
    const seqBefore = await readHookSeq(helper);
    await runBtn.click();
    const hook = await waitForHookResult(helper, 'audio_transcriber', {
      afterSeq: seqBefore,
      matches: (payload) => payload.final === true && payload.mode === 'AUDIO_CLIPS',
      timeoutMs: Math.max(timeoutMs, 120000),
      description: 'TTS round-trip CPU transcription',
    });
    const segments: Array<{ transcript?: string; text?: string }> = hook.payload?.segments ?? [];
    const joined = segments
      .map((s) => (s.transcript ?? s.text ?? '').trim())
      .filter(Boolean)
      .join(' ')
      .trim();
    return joined || String(hook.payload?.transcript ?? '').trim();
  }

  private async closeContext(): Promise<void> {
    this.asrHelperReady = false;
    this.asrHelperPage = null;
    this.page = null;
    if (this.context) {
      await this.context.close().catch(() => {});
      this.context = null;
    }
  }

  async dispose(): Promise<void> {
    await this.closeContext();
  }
}

interface CasePageTracker {
  pageErrors: string[];
  consoleErrors: string[];
  localNetErrors: string[];
  externalNetErrors: string[];
  workerGpuStats: GpuStats | null;
  attach(page: Page): () => void;
}

function createPageTracker(appOrigin: string): CasePageTracker {
  const tracker: CasePageTracker = {
    pageErrors: [],
    consoleErrors: [],
    localNetErrors: [],
    externalNetErrors: [],
    workerGpuStats: null,
    attach(page: Page) {
      const onPageError = (err: Error) => tracker.pageErrors.push(err?.message || String(err));
      const onConsole = (msg: ConsoleMessage) => {
        if (msg.type() === 'log' && msg.text().startsWith(GPU_AUDIT_LOG_PREFIX)) {
          const parsed = parseGpuAuditLog(msg.text());
          if (parsed) tracker.workerGpuStats = parsed;
          return;
        }
        if (msg.type() !== 'error' || isBenignMediaPipeCppError(msg.text()) || isBenignViteDevError(msg.text())) return;
        const url = msg.location()?.url || '';
        if (isExternalConnectionError(msg.text(), url, appOrigin)) {
          tracker.externalNetErrors.push(`${msg.text().replace('Failed to load resource: ', '')} ${url}`);
          return;
        }
        tracker.consoleErrors.push(msg.text());
      };
      const onReqFailed = (req: Request) => {
        if (req.url().startsWith(appOrigin)) {
          const errorText = req.failure()?.errorText || '';
          if (isBenignAbortedWasmRequest(req.url(), errorText, appOrigin)) return;
          tracker.localNetErrors.push(`REQUEST_FAILED ${req.url()}${errorText ? ` (${errorText})` : ''}`);
        }
      };
      const onResponse = (res: Response) => {
        if (res.url().startsWith(appOrigin) && res.status() >= 400) {
          tracker.localNetErrors.push(`HTTP_${res.status()} ${res.url()}`);
        }
      };
      page.on('pageerror', onPageError);
      page.on('console', onConsole);
      page.on('requestfailed', onReqFailed);
      page.on('response', onResponse);
      return () => {
        page.off('pageerror', onPageError);
        page.off('console', onConsole);
        page.off('requestfailed', onReqFailed);
        page.off('response', onResponse);
      };
    },
  };
  return tracker;
}

async function openTaskAndLoadModel(
  page: Page,
  baseUrl: string,
  tc: SpecCase,
  selectValue: string,
  loadTimeoutMs: number
): Promise<string> {
  await page.goto(`${baseUrl}#/home`, { waitUntil: 'domcontentloaded' });
  await page.evaluate(() => {
    window.localStorage.removeItem('mediapipe-running-mode');
    window.localStorage.removeItem('mediapipe-webcam-active');
  });

  await page.locator(`a.cover-card[href="${tc.sample}"]`).first().click();
  await page.locator(`h2:has-text("${tc.heading}")`).first().waitFor({ state: 'visible', timeout: 20000 });

  if (tc.task === 'dino_game') {
    await page.click(tc.mode.startsWith('image') ? '#dm-mode-image' : '#dm-mode-text');
  }
  await selectDelegateAndLoadModel(page, tc.delegate, selectValue, loadTimeoutMs);
  return readDelegateValue(page, tc.delegate);
}

/** Transforms normalized vision task hook payload into the shared spec observation shape. */
function mapVisionPayload(task: string, payload: Record<string, any>): Record<string, any> {
  if (task === 'object_detector') {
    return {
      imageWidth: payload.imageWidth ?? 0,
      imageHeight: payload.imageHeight ?? 0,
      detections: payload.detections ?? [],
    };
  }
  if (task === 'face_detector') {
    return {
      imageWidth: payload.imageWidth ?? 0,
      imageHeight: payload.imageHeight ?? 0,
      detections: (payload.detections ?? []).map((d: any) => ({
        score: d.score,
        box: d.box,
        keypoints: (d.keypoints ?? []).map((k: any) => (Array.isArray(k) ? k : [k.x, k.y])),
      })),
    };
  }
  if (task === 'face_landmarker') {
    return {
      faces: (payload.faces ?? []).map((f: any) => ({ landmarks: f.landmarks ?? [] })),
      blendshapeCounts: payload.blendshapeCounts ?? [],
      matrixShapes: payload.matrixShapes ?? [],
      values: payload.values ?? {},
    };
  }
  if (task === 'hand_landmarker') {
    return {
      hands: (payload.hands ?? []).map((h: any) => ({
        landmarks: h.landmarks ?? [],
        handedness: h.handedness,
        handednessScore: h.handednessScore,
      })),
    };
  }
  if (task === 'pose_landmarker') {
    const mask = payload.mask
      ? {
          ...payload.mask,
          imageWidth: payload.imageWidth ?? 0,
          imageHeight: payload.imageHeight ?? 0,
        }
      : null;
    return {
      poses: (payload.poses ?? []).map((p: any) => ({ landmarks: p.landmarks ?? [] })),
      mask,
    };
  }
  if (task === 'holistic_landmarker') {
    const imgW = payload.imageWidth ?? 0;
    const imgH = payload.imageHeight ?? 0;
    const mask = payload.mask
      ? {
          ...payload.mask,
          ...(imgW > 0 && imgH > 0 ? { imageAspect: Number((imgW / imgH).toFixed(5)) } : {}),
        }
      : null;
    return {
      pose: payload.pose ?? [],
      face: payload.face ?? [],
      leftHand: payload.leftHand ?? [],
      rightHand: payload.rightHand ?? [],
      blendshapeCount: payload.blendshapeCount ?? 0,
      mask,
    };
  }
  if (task === 'image_classifier') {
    return {
      categories: payload.categories ?? [],
    };
  }
  if (task === 'gesture_recognizer') {
    return {
      hands: (payload.hands ?? []).map((h: any) => ({
        landmarks: h.landmarks ?? [],
        gesture: h.gesture,
        score: h.score,
        handedness: h.handedness,
      })),
    };
  }
  return payload;
}

const STANDARD_VISION_TASKS = new Set([
  'object_detector',
  'face_detector',
  'face_landmarker',
  'hand_landmarker',
  'pose_landmarker',
  'holistic_landmarker',
  'image_classifier',
  'gesture_recognizer',
]);

async function applyVisionOptions(page: Page, tc: SpecCase, infTimeoutMs: number): Promise<void> {
  const opts = tc.options || {};
  if (tc.task === 'object_detector' && typeof opts.scoreThreshold === 'number') {
    await setRangeValue(page, '#score-threshold', opts.scoreThreshold);
  }
  if (tc.task === 'hand_landmarker' && typeof opts.numHands === 'number') {
    await setRangeValue(page, '#num-hands', opts.numHands);
  }
  if (tc.task === 'face_landmarker' && typeof opts.numFaces === 'number') {
    await setRangeValue(page, '#num-faces', opts.numFaces);
  }
  if (tc.task === 'image_classifier') {
    if (typeof opts.maxResults === 'number') {
      await setRangeValue(page, '#max-results', opts.maxResults);
    }
    // Lower UI default 50% threshold so multi-class top-K scores (e.g. cat breeds >= 0.15) are not dropped.
    await setRangeValue(page, '#score-threshold', 0);
  }
  if (tc.task === 'pose_landmarker' && opts.outputSegmentationMasks) {
    const checkbox = page.locator('#output-segmentation-masks');
    if ((await checkbox.count()) > 0 && !(await checkbox.isChecked())) {
      await checkbox.check();
      await ensureVisionReadyForImage(page, infTimeoutMs);
    }
  }
}

function buildDecisionJsonRequest(tc: SpecCase): { json: string; expectedKind: string } {
  const evaluate = String(tc.options?.evaluate || 'schema');
  const q = tc.questions || {};
  if (evaluate === 'schema' || evaluate === 'json') {
    const schema = {
      context: '',
      questions: [
        {
          id: 'urgent',
          type: 'binary',
          prompt: q.urgent.condition,
          threshold: 0.5,
        },
        {
          id: 'department',
          type: 'categorical',
          prompt: 'Which department should handle this ticket?',
          options: Object.entries(q.department.criteria as Record<string, string>).map(([label, description]) => ({
            label,
            description,
          })),
        },
        {
          id: 'severity',
          type: 'ordinal',
          prompt: 'Rate the severity of this support ticket.',
          options: (q.severity.rubric as string[]).map((description, i) => ({
            label: String(i + 1),
            description,
          })),
        },
      ],
    };
    return { json: JSON.stringify(schema, null, 2), expectedKind: 'schema' };
  }
  if (evaluate === 'boolean') {
    return {
      json: JSON.stringify({ type: 'boolean', question: { condition: q.urgent.condition, threshold: 0.5 } }, null, 2),
      expectedKind: 'boolean',
    };
  }
  if (evaluate === 'choice') {
    return {
      json: JSON.stringify(
        {
          type: 'choice',
          question: {
            criteria: q.department.criteria,
            instructions: 'Which department should handle this ticket?',
          },
        },
        null,
        2
      ),
      expectedKind: 'choice',
    };
  }
  return {
    json: JSON.stringify(
      {
        type: 'score',
        question: {
          rubric: q.severity.rubric,
          instructions: 'Rate the severity of this support ticket.',
        },
      },
      null,
      2
    ),
    expectedKind: 'score',
  };
}

function mapDecisionResult(evaluate: string, raw: any): Record<string, any> {
  if (evaluate === 'boolean') {
    return {
      urgent: {
        value: Boolean(raw?.value),
        probabilityTrue: raw?.probabilityTrue,
      },
    };
  }
  if (evaluate === 'choice') {
    return {
      department: {
        selected: raw?.selectedKey,
        probabilities: raw?.probabilities ?? {},
      },
    };
  }
  if (evaluate === 'score') {
    return {
      severity: {
        expectedScore: raw?.expectedScore,
        probabilities: raw?.probabilities ?? [],
      },
    };
  }
  // schema / json
  const urgent = raw?.urgent;
  const dept = raw?.department;
  const sev = raw?.severity;
  const deptProbs: Record<string, number> = {};
  for (const p of dept?.probabilities ?? []) {
    deptProbs[p.label] = p.probability;
  }
  return {
    urgent: {
      value: urgent?.label === 'true',
      probabilityTrue: urgent?.probability,
    },
    department: {
      selected: dept?.label,
      probabilities: deptProbs,
    },
    severity: {
      expectedScore: sev?.expectedScore,
      probabilities: (sev?.probabilities ?? []).map((p: any) => p.probability),
    },
  };
}

const DINO_SCENE_PATTERNS: Record<string, RegExp> = {
  JUMP: /^Ground obstacle right ahead/,
  DUCK: /^Low flying obstacle right ahead/,
};

/**
 * Runs one spec case against the live web app through real UI controls and
 * returns the platform-neutral observation entry for `verify_observations.py`.
 */
export async function runSpecCase(
  session: SpecBrowserSession,
  tc: SpecCase,
  assetsDir: string
): Promise<{
  observation: SpecObservationEntry;
  gpuStats: GpuStats;
  fallbackDetails: string;
}> {
  const startMs = Date.now();
  await session.initCapabilities();
  const timeoutScale = session.timeoutScaleFor(tc.domain);
  const loadTimeoutMs = (tc.largeModel ? 600000 : 120000) * timeoutScale;
  const infTimeoutMs = (tc.largeModel ? 120000 : 60000) * timeoutScale;
  const selectValue = toWebModelSelectValue(tc.domain, tc.task, tc.modelId);

  const usesVideo = tc.mode === 'video' || tc.mode === 'video-freeze';
  const usesMic = tc.mode === 'mic';
  const usesCapture = usesVideo || usesMic;

  let combinedGpu: GpuStats = {
    webglPrograms: 0,
    webglMlPrograms: 0,
    webglDrawCalls: 0,
    webglMlDrawCalls: 0,
    webgpuPipelines: 0,
    webgpuDispatches: 0,
    webgpuSubmits: 0,
  };
  let fallbackDetails = '';
  const runs: SpecObservationRun[] = [];
  const logLines: string[] = [];
  const outputs: string[] = [];
  const outputsDir = process.env.MEDIAPIPE_OUTPUTS_DIR?.trim() || '';
  let shotIndex = 0;
  let activePage: Page | null = null;

  const slugify = (text: string) =>
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 48) || 'step';

  const captureScreenshot = async (page: Page, label?: string) => {
    if (!outputsDir || page.isClosed()) return;
    try {
      shotIndex += 1;
      const fileName = label ? `${String(shotIndex).padStart(2, '0')}_${slugify(label)}.png` : 'screenshot.png';
      const relPath = `cases/${tc.id}/${fileName}`;
      const absPath = path.join(outputsDir, 'cases', tc.id, fileName);
      fs.mkdirSync(path.dirname(absPath), { recursive: true });
      await page.screenshot({ path: absPath, animations: 'disabled', timeout: 10000 });
      outputs.push(relPath);
    } catch {
      // Never fail a validation case if a screenshot capture times out.
    }
  };

  const saveWavOutput = (wavBase64: string, fileName = 'speech.wav') => {
    if (!outputsDir || !wavBase64) return;
    try {
      const relPath = `cases/${tc.id}/${fileName}`;
      const absPath = path.join(outputsDir, 'cases', tc.id, fileName);
      fs.mkdirSync(path.dirname(absPath), { recursive: true });
      fs.writeFileSync(absPath, Buffer.from(wavBase64, 'base64'));
      outputs.push(relPath);
    } catch {
      // Never fail a validation case if saving an output artifact fails.
    }
  };

  // Multi-step video tasks (image_classifier, gesture_recognizer) need Chrome
  // relaunched with a different Y4M fake camera file per step image.
  const isMultiStepVideo = usesVideo && STANDARD_VISION_TASKS.has(tc.task) && tc.steps.length > 1;

  try {
    if (isMultiStepVideo) {
      for (const step of tc.steps) {
        const y4m = await session.ensureY4m(path.join(assetsDir, step.image!));
        const page = await session.ensurePageForMedia({ video: y4m }, true);
        activePage = page;
        const tracker = createPageTracker(session.appOrigin);
        await page.goto('about:blank');
        const detach = tracker.attach(page);
        try {
          const loadedDelegate = await openTaskAndLoadModel(page, session.baseUrl, tc, selectValue, loadTimeoutMs);
          const fromLoadedModel = (payload: Record<string, any>) =>
            payload.model === selectValue && payload.delegate === loadedDelegate;
          await ensureVisionReadyForImage(page, infTimeoutMs);
          await applyVisionOptions(page, tc, infTimeoutMs);
          await enableVisionWebcam(page);
          const hook = await waitForHookResult(page, tc.task, {
            afterSeq: await readHookSeq(page),
            matches: (payload) => payload.mode === 'VIDEO' && fromLoadedModel(payload),
            timeoutMs: infTimeoutMs,
            description: `a VIDEO ${tc.task} result for ${step.key}`,
          });
          await captureScreenshot(page, step.key);
          await cleanupWebcamIfActive(page);
          runs.push({ key: step.key, data: mapVisionPayload(tc.task, hook.payload || {}) });

          const fallbackWarning = tc.delegate === 'GPU' ? await readText(page, '#fallback-warning') : '';
          const actualDelegateValue = await readDelegateValue(page, tc.delegate);
          if (tc.delegate === 'GPU' && (Boolean(fallbackWarning) || actualDelegateValue === 'CPU')) {
            fallbackDetails = fallbackWarning || 'GPU fell back to CPU';
          }
          const mainStats = await page.evaluate(() => (window as any).__mpGpuAudit || null).catch(() => null);
          combinedGpu = combineGpuStats(combinedGpu, combineGpuStats(tracker.workerGpuStats, mainStats));
          if (tracker.pageErrors.length || tracker.consoleErrors.length || tracker.localNetErrors.length) {
            throw new Error(
              `Runtime errors detected: ${[...tracker.pageErrors, ...tracker.consoleErrors, ...tracker.localNetErrors].join(' | ')}`
            );
          }
        } finally {
          detach();
        }
      }
    } else {
      // Single browser session for this case.
      let videoPath: string | null = null;
      let audioPath: string | null = null;
      if (usesVideo && tc.steps[0]?.image) {
        videoPath = await session.ensureY4m(path.join(assetsDir, tc.steps[0].image));
      }
      if (usesMic && tc.steps[0]?.audio) {
        audioPath = path.join(assetsDir, tc.steps[0].audio);
      }

      const page = await session.ensurePageForMedia({ video: videoPath, audio: audioPath }, usesCapture);
      activePage = page;
      const tracker = createPageTracker(session.appOrigin);
      await page.goto('about:blank');
      const detach = tracker.attach(page);

      let ttsWavBase64: string | null = null;
      let ttsSnapshotTaken = false;

      try {
        const loadedDelegate = await openTaskAndLoadModel(page, session.baseUrl, tc, selectValue, loadTimeoutMs);
        const fromLoadedModel = (payload: Record<string, any>) =>
          payload.model === selectValue && payload.delegate === loadedDelegate;

        if (STANDARD_VISION_TASKS.has(tc.task)) {
          await ensureVisionReadyForImage(page, infTimeoutMs);
          await applyVisionOptions(page, tc, infTimeoutMs);
          if (usesVideo) {
            await enableVisionWebcam(page);
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: await readHookSeq(page),
              matches: (payload) => payload.mode === 'VIDEO' && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `a VIDEO ${tc.task} result`,
            });
            runs.push({ key: tc.steps[0].key, data: mapVisionPayload(tc.task, hook.payload || {}) });
          } else {
            for (const step of tc.steps) {
              const seqBefore = await readHookSeq(page);
              await page.setInputFiles('#image-upload', path.join(assetsDir, step.image!));
              const hook = await waitForHookResult(page, tc.task, {
                afterSeq: seqBefore,
                matches: (payload) =>
                  payload.mode === 'IMAGE' && payload.image === step.image && fromLoadedModel(payload),
                timeoutMs: infTimeoutMs,
                description: `an IMAGE ${tc.task} result for ${step.image}`,
              });
              await ensureVisionReadyForImage(page, infTimeoutMs);
              await captureScreenshot(page, tc.steps.length > 1 ? step.key : undefined);
              runs.push({ key: step.key, data: mapVisionPayload(tc.task, hook.payload || {}) });
            }
          }
        } else if (tc.task === 'image_segmenter') {
          await ensureVisionReadyForImage(page, infTimeoutMs);
          const step = tc.steps[0];
          const segmentation = (extra: {
            afterSeq?: number;
            matches: (payload: Record<string, any>) => boolean;
            description: string;
          }) =>
            waitForHookResult(page, tc.task, {
              timeoutMs: infTimeoutMs,
              afterSeq: extra.afterSeq,
              description: extra.description,
              matches: (payload) => fromLoadedModel(payload) && extra.matches(payload),
            });

          let catHook: HookRecord;
          if (usesVideo) {
            await enableVisionWebcam(page);
            catHook = await segmentation({
              afterSeq: await readHookSeq(page),
              matches: (payload) => payload.mode === 'VIDEO' && payload.outputType === 'CATEGORY_MASK',
              description: 'a live webcam category mask',
            });
          } else {
            const seqBefore = await readHookSeq(page);
            await page.setInputFiles('#image-upload', path.join(assetsDir, step.image!));
            catHook = await segmentation({
              afterSeq: seqBefore,
              matches: (payload) =>
                payload.mode === 'IMAGE' && payload.outputType === 'CATEGORY_MASK' && payload.image === step.image,
              description: `a category mask of ${step.image}`,
            });
          }

          const catPayload = catHook.payload || {};
          const labels: string[] = catPayload.labels || [];
          const hasBgLabel = labels.includes('background');
          const catStats = catPayload.maskStats || {};
          const classes = (catStats.categories || []).map((c: any) => ({
            index: c.index,
            label: c.index < labels.length ? labels[c.index] : !hasBgLabel ? 'background' : String(c.index),
            fraction: c.fraction,
            centroid: c.centroid,
          }));

          let confidenceData: Record<string, any> | null = null;
          const confCategory = tc.options?.confidenceCategory as string | undefined;
          if (confCategory) {
            const classIndex = labels.indexOf(confCategory);
            if (classIndex < 0) {
              throw new Error(`Model has no "${confCategory}" class; labels: ${labels.join(', ')}`);
            }
            const seqBefore = await readHookSeq(page);
            await page.selectOption('#output-type', 'CONFIDENCE_MASKS');
            if ((await page.locator('#class-select').inputValue()) !== String(classIndex)) {
              await page.selectOption('#class-select', String(classIndex));
            }
            const confHook = await segmentation({
              afterSeq: seqBefore,
              matches: (payload) =>
                payload.mode === 'IMAGE' &&
                payload.outputType === 'CONFIDENCE_MASKS' &&
                payload.confidenceClass === classIndex &&
                payload.image === step.image,
              description: `a confidence mask for "${confCategory}"`,
            });
            const ms = confHook.payload?.maskStats || {};
            const c = ms.confidence || {};
            confidenceData = {
              category: confCategory,
              index: classIndex,
              count: ms.confidenceMaskCount ?? labels.length,
              width: c.width,
              height: c.height,
              channels: c.channels ?? 1,
              min: c.min,
              max: c.max,
              nonFinite: c.nonFiniteCount ?? 0,
              fraction: c.aboveHalfFraction,
              centroid: c.centroid,
            };
          }

          runs.push({
            key: step.key,
            data: {
              imageWidth: catPayload.imageWidth ?? 0,
              imageHeight: catPayload.imageHeight ?? 0,
              maskWidth: catStats.width ?? 0,
              maskHeight: catStats.height ?? 0,
              labels,
              classes,
              confidence: confidenceData,
            },
          });
        } else if (tc.task === 'interactive_segmenter') {
          await page.evaluate((probes) => {
            (window as any).__mpInteractiveProbes = probes;
          }, tc.probes || {});

          let target = page.locator('#output_canvas');
          const mirrorX = tc.mode === 'video-freeze';
          if (tc.mode === 'video-freeze') {
            await page.click('#view-mode-toggle button[data-value="video"]');
            await page.locator('#webcamButton').click();
            await waitForCondition(async () => await page.locator('#freezeButton').isEnabled(), {
              page,
              timeoutMs: 30000,
              description: 'freezeButton enabled',
            });
            await page.waitForTimeout(700);
            await page.locator('#freezeButton').click();
            await waitForCondition(
              async () => /Frozen!/i.test(await readText(page, '#status-message')),
              { page, timeoutMs: 15000, description: 'interactive segmenter frozen frame ready' }
            );
            target = page.locator('#webcam-overlay');
          } else {
            const imgFile = tc.steps[0].image!;
            await page.setInputFiles('#image-upload', path.join(assetsDir, imgFile));
            await waitForCondition(
              async () =>
                page.evaluate((expectedName) => {
                  const img = document.getElementById('test-image') as HTMLImageElement | null;
                  const status = (document.getElementById('status-message')?.textContent || '').trim();
                  return Boolean(
                    img &&
                      img.dataset.uploadedName === expectedName &&
                      img.complete &&
                      img.naturalWidth > 0 &&
                      status === 'Ready'
                  );
                }, imgFile),
              { page, timeoutMs: 30000, description: `interactive segmenter image ${imgFile} ready` }
            );
          }

          await target.waitFor({ state: 'visible', timeout: 10000 });
          await page.waitForTimeout(250);

          const drawLine = async (
            box: { x: number; y: number; width: number; height: number },
            x1: number,
            y1: number,
            x2: number,
            y2: number
          ) => {
            const fx = (v: number) => (mirrorX ? 1 - v : v);
            await page.mouse.move(box.x + box.width * fx(x1), box.y + box.height * y1);
            await page.mouse.down();
            await page.mouse.move(box.x + box.width * fx(x2), box.y + box.height * y2, { steps: 10 });
            await page.mouse.up();
          };

          const drawLassoBox = async (
            box: { x: number; y: number; width: number; height: number },
            x0: number,
            y0: number,
            x1: number,
            y1: number
          ) => {
            const fx = (v: number) => (mirrorX ? 1 - v : v);
            const pt = (x: number, y: number): [number, number] => [box.x + box.width * fx(x), box.y + box.height * y];
            await page.mouse.move(...pt(x0, y0));
            await page.mouse.down();
            await page.mouse.move(...pt(x1, y0), { steps: 6 });
            await page.mouse.move(...pt(x1, y1), { steps: 6 });
            await page.mouse.move(...pt(x0, y1), { steps: 6 });
            await page.mouse.move(...pt(x0, y0), { steps: 6 });
            await page.mouse.up();
          };

          for (let i = 0; i < tc.steps.length; i++) {
            const step = tc.steps[i];
            if (i > 0) {
              await page.click('#clear-strokes-btn');
              await page.waitForTimeout(200);
            }
            const box = await target.boundingBox();
            if (!box) throw new Error('Missing bounding box of interactive segmenter drawing surface');

            let expectedStrokes = 1;
            let hook: HookRecord;
            if (tc.options?.select === 'lasso' && step.lasso) {
              await page.selectOption('#stroke-mode-select', '3');
              const seqBefore = await readHookSeq(page);
              await drawLassoBox(box, step.lasso[0], step.lasso[1], step.lasso[2], step.lasso[3]);
              hook = await waitForHookResult(page, tc.task, {
                afterSeq: seqBefore,
                matches: (payload) => payload.strokeCount === expectedStrokes && fromLoadedModel(payload),
                timeoutMs: infTimeoutMs,
                description: `lasso mask for ${step.key}`,
              });
            } else if (step.point) {
              await page.selectOption('#stroke-mode-select', '1');
              const [px, py] = step.point;
              const seqBefore = await readHookSeq(page);
              // InteractiveSegmenterTask enforces MIN_STROKE_LENGTH = 0.05; draw a 0.06 stroke centred on the point.
              await drawLine(box, Math.max(0.01, px - 0.03), py, Math.min(0.99, px + 0.03), py);
              hook = await waitForHookResult(page, tc.task, {
                afterSeq: seqBefore,
                matches: (payload) => payload.strokeCount === expectedStrokes && fromLoadedModel(payload),
                timeoutMs: infTimeoutMs,
                description: `positive stroke mask for ${step.key}`,
              });
            } else {
              throw new Error(`Interactive segmenter step "${step.key}" has neither point nor lasso`);
            }

            if (step.negativeStroke) {
              expectedStrokes++;
              await page.selectOption('#stroke-mode-select', '2');
              const seqBefore = await readHookSeq(page);
              const [nx1, ny1, nx2, ny2] = step.negativeStroke;
              await drawLine(box, nx1, ny1, nx2, ny2);
              hook = await waitForHookResult(page, tc.task, {
                afterSeq: seqBefore,
                matches: (payload) => payload.strokeCount === expectedStrokes && fromLoadedModel(payload),
                timeoutMs: infTimeoutMs,
                description: `negative stroke mask for ${step.key}`,
              });
            }

            await ensureVisionReadyForImage(page, infTimeoutMs);
            await captureScreenshot(page, tc.steps.length > 1 ? step.key : undefined);
            const p = hook.payload || {};
            const ms = p.maskStats || {};
            runs.push({
              key: step.key,
              data: {
                imageWidth: p.imageWidth ?? 0,
                imageHeight: p.imageHeight ?? 0,
                mask: {
                  width: ms.width ?? 0,
                  height: ms.height ?? 0,
                  channels: ms.channels ?? 1,
                  min: ms.min,
                  max: ms.max,
                  nonFinite: ms.nonFiniteCount ?? 0,
                },
                fraction: ms.foregroundFraction,
                centroid: ms.foregroundCentroid,
                bounds: ms.foregroundBox,
                probes: ms.probes ?? {},
              },
            });
          }
        } else if (tc.task === 'image_embedder') {
          let current1 = '';
          let current2 = '';
          for (const step of tc.steps) {
            const first = step.pair![0].image!;
            const second = step.pair![1].image!;
            const seqBefore = await readHookSeq(page);
            if (current1 !== first) {
              await page.setInputFiles('#image-upload-1', path.join(assetsDir, first));
              current1 = first;
            }
            if (current2 !== second) {
              await page.setInputFiles('#image-upload-2', path.join(assetsDir, second));
              current2 = second;
            }
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) =>
                fromLoadedModel(payload) && payload.images?.[0] === first && payload.images?.[1] === second,
              timeoutMs: infTimeoutMs,
              description: `image similarity for ${step.key}`,
            });
            await captureScreenshot(page, step.key);
            runs.push({ key: step.key, data: { similarity: hook.payload?.similarity } });
          }
        } else if (tc.task === 'audio_classifier') {
          const step = tc.steps[0];
          if (tc.mode === 'file') {
            if (typeof tc.options?.maxResults === 'number') {
              await setRangeValue(page, '#max-results', tc.options.maxResults);
            }
            // Allow all windows (including the trailing partial 5th window) to return categories.
            await setRangeValue(page, '#score-threshold', 0);
            await page.click('#view-mode-toggle button[data-value="file"]');
            await page.setInputFiles('#audio-upload', path.join(assetsDir, step.audio!));
            const runBtn = page.locator('#run-file-classification');
            await runBtn.waitFor({ state: 'visible', timeout: 10000 });
            const seqBefore = await readHookSeq(page);
            await runBtn.click();
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) => payload.mode === 'AUDIO_CLIPS' && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: 'audio file classification result',
            });
            runs.push({ key: step.key, data: { results: hook.payload?.results ?? [] } });
          } else {
            const recBtn = await startMicRecording(page);
            const streamResults: Array<{ categories: Array<{ label: string; score: number }> }> = [];
            let lastSeq = await readHookSeq(page);
            const recordUntil = Date.now() + 5000;
            while (Date.now() < recordUntil) {
              const record = (await page.evaluate(
                (t) => (window as any).__mpTestResults?.results?.[t] ?? null,
                tc.task
              )) as HookRecord | null;
              if (record && record.seq > lastSeq && fromLoadedModel(record.payload || {})) {
                lastSeq = record.seq;
                for (const r of record.payload?.results ?? []) {
                  streamResults.push({ categories: r.categories ?? [] });
                }
              }
              await page.waitForTimeout(60);
            }
            await recBtn.click();
            runs.push({ key: step.key, data: { results: streamResults } });
          }
        } else if (tc.task === 'audio_transcriber') {
          const step = tc.steps[0];
          const seqBefore = await readHookSeq(page);
          if (tc.mode === 'file') {
            await page.click('#view-mode-toggle button[data-value="file"]');
            await page.setInputFiles('#audio-upload', path.join(assetsDir, step.audio!));
            const runBtn = page.locator('#run-file-transcription');
            await waitForCondition(async () => await runBtn.isEnabled(), {
              page,
              timeoutMs: 15000,
              description: 'run-file-transcription enabled',
            });
            await runBtn.click();
          } else {
            const recBtn = await startMicRecording(page);
            await page.waitForTimeout(6000);
            await recBtn.click();
          }
          const streamMode = tc.mode === 'file' ? 'AUDIO_CLIPS' : 'AUDIO_STREAM';
          const hook = await waitForHookResult(page, tc.task, {
            afterSeq: seqBefore,
            matches: (payload) => payload.final === true && payload.mode === streamMode && fromLoadedModel(payload),
            timeoutMs: infTimeoutMs,
            description: 'final audio transcript',
          });
          const p = hook.payload || {};
          runs.push({
            key: step.key,
            data: {
              clipMs: p.audioMs ?? 0,
              segments: (p.segments ?? []).map((s: any) => ({
                transcript: s.transcript ?? s.text ?? '',
                isFinal: Boolean(s.isFinal ?? true),
                fromMs: s.fromMs,
                toMs: s.toMs,
              })),
            },
          });
        } else if (tc.task === 'text_to_speech') {
          const step = tc.steps[0];
          const btnSelector = tc.mode === 'stream' ? '#tts-stream-btn' : '#tts-speak-btn';
          const actionBtn = page.locator(btnSelector);
          await waitForCondition(async () => await actionBtn.isEnabled(), {
            page,
            timeoutMs: 20000,
            description: `${btnSelector} enabled`,
          });
          await page.fill('#tts-text-input', step.text!);
          const seqBefore = await readHookSeq(page);
          await actionBtn.click();
          const hook = await waitForHookResult(page, tc.task, {
            afterSeq: seqBefore,
            matches: (payload) => payload.text === step.text && fromLoadedModel(payload),
            timeoutMs: infTimeoutMs * 3,
            description: `TTS ${tc.mode} synthesis`,
          });

          // Snapshot TTS GPU audit stats BEFORE running CPU Parakeet round-trip.
          const mainStats = await page.evaluate(() => (window as any).__mpGpuAudit || null).catch(() => null);
          combinedGpu = combineGpuStats(tracker.workerGpuStats, mainStats);
          ttsSnapshotTaken = true;
          ttsWavBase64 = await page.evaluate(() => (window as any).__mpGetLastTtsWav?.() ?? null);
          if (ttsWavBase64) {
            saveWavOutput(ttsWavBase64);
          }

          let heard: string | null = null;
          let heardError: string | null = null;
          if (tc.listenWith) {
            if (!ttsWavBase64) {
              heardError = 'TTS did not expose WAV buffer (__mpGetLastTtsWav returned null)';
            } else {
              try {
                heard = await session.transcribeWavOnCpu(Buffer.from(ttsWavBase64, 'base64'), infTimeoutMs * 2);
              } catch (err: any) {
                heardError = err?.message || String(err);
              }
            }
          }

          const p = hook.payload || {};
          runs.push({
            key: step.key,
            data: {
              pieces: p.pieces ?? [],
              sampleRateHz: p.sampleRateHz ?? 0,
              durationSec: p.durationSec ?? 0,
              rms: p.rms ?? 0,
              peak: p.peak ?? 0,
              nonFinite: p.nonFinite ?? p.nonFiniteCount ?? 0,
              wordTimestamps: p.wordTimestamps ?? [],
              heard,
              heardError,
            },
          });
        } else if (tc.task === 'text_classifier') {
          const btn = page.locator('#classify-btn');
          for (const step of tc.steps) {
            await waitForCondition(async () => await btn.isEnabled(), {
              page,
              timeoutMs: 20000,
              description: '#classify-btn enabled',
            });
            const seqBefore = await readHookSeq(page);
            await page.fill('#text-input', step.text!);
            await btn.click();
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) => payload.text === step.text && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `text_classifier result for ${step.key}`,
            });
            runs.push({ key: step.key, data: { categories: hook.payload?.categories ?? [] } });
          }
        } else if (tc.task === 'language_detector') {
          // Lower score threshold from default 0.5 to 0 so languages with score >= 0.3 (e.g. zh) are returned.
          await setRangeValue(page, '#score-threshold', 0);
          await waitForNoLoadInFlight(page, loadTimeoutMs);
          const btn = page.locator('#detect-btn');
          for (const step of tc.steps) {
            await waitForCondition(async () => await btn.isEnabled(), {
              page,
              timeoutMs: 20000,
              description: '#detect-btn enabled',
            });
            const seqBefore = await readHookSeq(page);
            await page.fill('#text-input', step.text!);
            await btn.click();
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) => payload.text === step.text && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `language_detector result for ${step.key}`,
            });
            const categories = (hook.payload?.languages ?? []).map((l: any) => ({
              label: l.code,
              score: l.probability,
            }));
            runs.push({ key: step.key, data: { categories } });
          }
        } else if (tc.task === 'text_embedder') {
          const btn = page.locator('#embed-btn');
          for (const step of tc.steps) {
            const t1 = step.pair![0].text!;
            const t2 = step.pair![1].text!;
            await waitForCondition(async () => await btn.isEnabled(), {
              page,
              timeoutMs: 20000,
              description: '#embed-btn enabled',
            });
            const seqBefore = await readHookSeq(page);
            await page.fill('#text-input-1', t1);
            await page.fill('#text-input-2', t2);
            await btn.click();
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) =>
                fromLoadedModel(payload) && payload.texts?.[0] === t1 && payload.texts?.[1] === t2,
              timeoutMs: infTimeoutMs,
              description: `text_embedder similarity for ${step.key}`,
            });
            runs.push({ key: step.key, data: { similarity: hook.payload?.similarity } });
          }
        } else if (tc.task === 'universal_embedder') {
          const l2Normalize = tc.options?.l2Normalize !== false;
          const btn = page.locator('#embed-btn');
          const waitUntilReady = () =>
            waitForCondition(async () => await btn.isEnabled(), {
              page,
              timeoutMs: loadTimeoutMs,
              description: 'embed-btn enabled',
            });
          await waitUntilReady();
          if ((await page.locator('#l2-normalize-select').inputValue()) !== String(l2Normalize)) {
            await page.selectOption('#l2-normalize-select', String(l2Normalize));
            await page.waitForTimeout(400);
            await waitUntilReady();
          }
          await page.evaluate(() => (window as any).__mpResetGpuInferenceCounters?.()).catch(() => {});

          let customA = '';
          let customB = '';
          for (const step of tc.steps) {
            const [itemA, itemB] = step.pair!;
            const expectedInputs = [
              itemA.text !== undefined
                ? { mode: 'text', value: itemA.text }
                : { mode: 'image', value: itemA.image! },
              itemB.text !== undefined
                ? { mode: 'text', value: itemB.text }
                : { mode: 'image', value: itemB.image! },
            ];

            if (itemA.text !== undefined) {
              await page.click('#mode-text-a');
              await page.fill('#input-text-a', itemA.text);
              customA = '';
            } else {
              await page.click('#mode-image-a');
              if (customA !== itemA.image!) {
                await page.setInputFiles('#custom-image-a', path.join(assetsDir, itemA.image!));
                await page.locator(`#preview-img-a[title="${itemA.image!}"]`).waitFor({ state: 'attached', timeout: 10000 });
                customA = itemA.image!;
              }
            }
            if (itemB.text !== undefined) {
              await page.click('#mode-text-b');
              await page.fill('#input-text-b', itemB.text);
              customB = '';
            } else {
              await page.click('#mode-image-b');
              if (customB !== itemB.image!) {
                await page.setInputFiles('#custom-image-b', path.join(assetsDir, itemB.image!));
                await page.locator(`#preview-img-b[title="${itemB.image!}"]`).waitFor({ state: 'attached', timeout: 10000 });
                customB = itemB.image!;
              }
            }

            await waitUntilReady();
            const seqBefore = await readHookSeq(page);
            await btn.click();
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) =>
                fromLoadedModel(payload) &&
                payload.l2Normalize === l2Normalize &&
                JSON.stringify(payload.inputs) === JSON.stringify(expectedInputs),
              timeoutMs: infTimeoutMs,
              description: `universal_embedder similarity for ${step.key}`,
            });
            runs.push({ key: step.key, data: { similarity: hook.payload?.similarity } });
          }
        } else if (tc.task === 'semantic_retriever') {
          const imagesPayload = (tc.index?.images || []).map((name) => {
            const filePath = path.join(assetsDir, name);
            const ext = path.extname(name).toLowerCase();
            const mimeType = ext === '.png' ? 'image/png' : 'image/jpeg';
            return {
              id: name,
              title: name,
              mimeType,
              base64: fs.readFileSync(filePath).toString('base64'),
            };
          });
          const docsPayload = (tc.index?.documents || []).map((text, idx) => ({
            id: `document ${idx + 1}`,
            title: `document ${idx + 1}`,
            text,
          }));
          const limit = typeof tc.options?.limit === 'number' ? tc.options.limit : 3;
          const minSimilarity = typeof tc.options?.minSimilarity === 'number' ? tc.options.minSimilarity : 0;

          await page.evaluate(
            ({ images, documents, opts }) => {
              const api = (window as any).__mpSemanticRetrieverTestApi;
              if (!api) throw new Error('__mpSemanticRetrieverTestApi not registered');
              api.setSpecCorpus(images, documents, opts);
            },
            { images: imagesPayload, documents: docsPayload, opts: { limit, minSimilarity } }
          );

          const btnIndex = page.locator('#btn-index');
          await waitForCondition(async () => await btnIndex.isEnabled(), {
            page,
            timeoutMs: 20000,
            description: 'btn-index enabled',
          });
          await page.evaluate(() => (window as any).__mpResetGpuInferenceCounters?.()).catch(() => {});
          await btnIndex.click();
          const queryInput = page.locator('#query-input');
          await waitForCondition(async () => await queryInput.isEnabled(), {
            page,
            timeoutMs: infTimeoutMs * 4,
            description: 'semantic indexing complete',
          });

          for (const step of tc.steps) {
            const query = step.query!;
            await waitForCondition(async () => await page.locator('#btn-search').isEnabled(), {
              page,
              timeoutMs: infTimeoutMs,
              description: 'btn-search enabled',
            });
            const seqBefore = await readHookSeq(page);
            await queryInput.fill(query);
            await page.click('#btn-search');
            const hook = await waitForHookResult(page, tc.task, {
              afterSeq: seqBefore,
              matches: (payload) => payload.query === query && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `semantic search for "${query}"`,
            });
            runs.push({
              key: step.key,
              data: {
                results: (hook.payload?.results ?? []).map((r: any) => ({ id: r.id, score: r.score })),
              },
            });
          }
        } else if (tc.task === 'decision_maker') {
          const evaluate = String(tc.options?.evaluate || 'schema');
          const { json, expectedKind } = buildDecisionJsonRequest(tc);

          // Expand configuration card if collapsed so the JSON editor is visible.
          const configToggle = page.locator('#dt-config-toggle');
          if ((await configToggle.getAttribute('aria-expanded')) === 'false') {
            await configToggle.click();
          }
          await page.click('#dt-kind-toggle button[data-value="json"]');
          await page.fill('#dt-json-text', json);
          if (evaluate !== 'json') {
            await page.click('#dt-json-to-form');
          }

          const evalBtn = page.locator(evaluate === 'json' ? '#dt-json-evaluate' : '#dt-evaluate');
          for (const step of tc.steps) {
            await waitForCondition(async () => await evalBtn.isEnabled(), {
              page,
              timeoutMs: 20000,
              description: 'decision evaluate button enabled',
            });
            const seqBefore = await readHookSeq(page);
            await page.fill('#dt-input', step.text!);
            await evalBtn.click();
            const hook = await waitForHookInHistory(page, 'decision_runtime', {
              afterSeq: seqBefore,
              matches: (payload) =>
                payload.kind === expectedKind &&
                payload.text === step.text &&
                payload.imageByteLength === 0 &&
                fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `a ${expectedKind} decision for ${step.key}`,
            });
            if (!hook.payload?.ok) {
              throw new Error(`Decision evaluation failed for ${step.key}: ${hook.payload?.error}`);
            }
            runs.push({
              key: step.key,
              data: mapDecisionResult(evaluate, hook.payload?.result),
            });
          }
        } else if (tc.task === 'id_photo') {
          const pack = String(tc.options?.pack || 'passport_id');
          const verdictSettled = async () => {
            const verdict = await readText(page, '#dv-verdict-title');
            return Boolean(verdict) && !/EVALUATING|LOADING/i.test(verdict);
          };
          await waitForCondition(verdictSettled, {
            page,
            timeoutMs: infTimeoutMs,
            description: 'first ID photo to be checked',
          });
          await page.click(`#dv-pack-chips .dv-pack-chip[data-pack-id="${pack}"]`);
          for (const step of tc.steps) {
            const presetId = step.image!;
            const presetBtn = page.locator(`#dv-preset-strip .dv-preset-btn[data-preset-id="${presetId}"]`);
            await presetBtn.click();
            const hook = await waitForHookInHistory(page, tc.task, {
              matches: (payload) => payload.photo === presetId && fromLoadedModel(payload),
              timeoutMs: infTimeoutMs,
              description: `ID photo evaluation of ${presetId}`,
            });
            await waitForCondition(
              async () => (await verdictSettled()) && (await presetBtn.evaluate((el) => el.classList.contains('active'))),
              { page, timeoutMs: infTimeoutMs, description: `${presetId} verdict settled` }
            );
            await captureScreenshot(page, step.key);
            runs.push({
              key: step.key,
              data: {
                rules: (hook.payload?.rules ?? []).map((r: any) => ({ id: r.id, passed: Boolean(r.passed) })),
              },
            });
          }
        } else if (tc.task === 'dino_game') {
          const versus = tc.options?.playMode === 'versus' || tc.mode.endsWith('versus');
          await page.click(versus ? '#dm-playmode-versus' : '#dm-playmode-tap');
          const stepBtn = page.locator('#dm-step');
          await waitForCondition(async () => await stepBtn.isEnabled(), {
            page,
            timeoutMs: 20000,
            description: 'dm-step enabled',
          });
          const seqStart = await readHookSeq(page);
          const getDecisions = async () =>
            (await readHookHistory(page, tc.task)).filter(
              (rec) => rec.seq > seqStart && rec.payload?.probabilities && fromLoadedModel(rec.payload)
            );
          const isRunning = async () => /Pause/i.test(await readText(page, '#dm-play'));
          const advanceUntilDecided = async (action: 'JUMP' | 'DUCK') => {
            const pattern = DINO_SCENE_PATTERNS[action];
            const deadline = Date.now() + infTimeoutMs;
            while (Date.now() < deadline) {
              const errMsg = await readStatusError(page);
              if (errMsg) throw new Error(errMsg);
              if ((await getDecisions()).some((rec) => pattern.test(String(rec.payload?.scene || '')))) return;
              if (await isRunning()) await page.waitForTimeout(100);
              else await stepBtn.click({ timeout: 5000 }).catch(() => {});
            }
            throw new Error(`The dino never decided about ${action} within ${infTimeoutMs}ms`);
          };
          await advanceUntilDecided('JUMP');
          if (!versus) await page.click('#dm-spawn-bird');
          await advanceUntilDecided('DUCK');
          if (await isRunning()) await page.click('#dm-play');
          await page.waitForTimeout(250);
          const hooks = await getDecisions();
          runs.push({
            key: tc.steps[0]?.key || 'game',
            data: {
              decisions: hooks.map((h) => ({
                scene: String(h.payload?.scene || ''),
                action: String(h.payload?.action || ''),
              })),
            },
          });
        } else {
          throw new Error(`No web task driver implemented for ${tc.domain}/${tc.task}`);
        }

        const fallbackWarning = tc.delegate === 'GPU' ? await readText(page, '#fallback-warning') : '';
        const actualDelegateValue = await readDelegateValue(page, tc.delegate);
        if (tc.delegate === 'GPU' && (Boolean(fallbackWarning) || actualDelegateValue === 'CPU')) {
          fallbackDetails = fallbackWarning || 'GPU fell back to CPU';
        }
        if (!ttsSnapshotTaken) {
          const mainStats = await page.evaluate(() => (window as any).__mpGpuAudit || null).catch(() => null);
          combinedGpu = combineGpuStats(tracker.workerGpuStats, mainStats);
        }
        if (!outputs.some((p) => p.endsWith('.png'))) {
          await captureScreenshot(page);
        }
        await cleanupWebcamIfActive(page);

        if (tracker.externalNetErrors.length > 0) {
          logLines.push(`External connection warnings: ${[...new Set(tracker.externalNetErrors)].join(', ')}`);
        }
        if (tracker.pageErrors.length || tracker.consoleErrors.length || tracker.localNetErrors.length) {
          throw new Error(
            `Runtime errors detected: ${[...tracker.pageErrors, ...tracker.consoleErrors, ...tracker.localNetErrors].join(' | ')}`
          );
        }
      } finally {
        detach();
      }
    }

    const gpuEvidence = fallbackDetails ? [] : gpuEvidenceLines(combinedGpu);
    logLines.push(`GPU stats: ${formatGpuStats(combinedGpu)}`);
    if (fallbackDetails) logLines.push(`Fallback: ${fallbackDetails}`);

    let error: string | null = null;
    if (tc.delegate === 'GPU' && fallbackDetails) {
      error = `GPU delegate was requested, but execution fell back to CPU (${fallbackDetails})`;
    } else if (tc.delegate === 'GPU' && !hasGpuExecution(combinedGpu)) {
      // Leave error null so verify_observations.py can classify as GPU_UNCONFIRMED (or fail if strict),
      // while spec-validation.spec.ts checks the GPU requirement explicitly unless ALLOW_UNCONFIRMED_GPU=1.
      logLines.push('WARNING: GPU delegate requested but zero WebGL ML draw calls and zero WebGPU dispatches observed');
    }

    return {
      observation: {
        id: tc.id,
        runs,
        error,
        gpuEvidence,
        outputs,
        durationSec: Number(((Date.now() - startMs) / 1000).toFixed(3)),
        log: logLines.join('\n'),
      },
      gpuStats: combinedGpu,
      fallbackDetails,
    };
  } catch (err: any) {
    if (activePage && !outputs.some((p) => p.endsWith('.png'))) {
      await captureScreenshot(activePage, 'error');
    }
    return {
      observation: {
        id: tc.id,
        runs,
        error: err?.message || String(err),
        gpuEvidence: [],
        outputs,
        durationSec: Number(((Date.now() - startMs) / 1000).toFixed(3)),
        log: logLines.join('\n'),
      },
      gpuStats: combinedGpu,
      fallbackDetails,
    };
  }
}
