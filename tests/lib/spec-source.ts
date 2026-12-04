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

import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const REPO_DIR = path.resolve(__dirname, '..', '..');
export const DEFAULT_CACHE_DIR = path.join(REPO_DIR, '.cache');
export const DEFAULT_ASSETS_DIR = path.join(REPO_DIR, 'tests', 'assets');
const SPEC_REPO_URL = 'https://github.com/google-ai-edge/mediapipe-samples.git';
const SPEC_SUBPATH = path.join('.github', 'scripts', 'release_validate');

export interface SpecAsset {
  url?: string;
  repo?: string;
  file?: string;
  revision?: string;
  sha256: string;
  bytes: number;
  kind: 'input' | 'model';
}

export interface SpecStep {
  key: string;
  caption?: string;
  image?: string;
  audio?: string;
  text?: string;
  pair?: Array<{ image?: string; text?: string }>;
  query?: string;
  point?: [number, number];
  lasso?: [number, number, number, number];
  negativeStroke?: [number, number, number, number];
  files?: Record<string, string>;
}

export interface SpecCase {
  id: string;
  domain: string;
  task: string;
  heading: string;
  sample: string;
  modelId: string;
  modelAsset: string;
  mode: string;
  delegate: 'CPU' | 'GPU';
  largeModel: boolean;
  options: Record<string, any>;
  steps: SpecStep[];
  probes?: Record<string, [number, number]>;
  index?: { images?: string[]; documents?: string[] };
  questions?: Record<string, any>;
  listenWith?: string;
}

export interface ExportedSpec {
  version: number;
  platform: string;
  cases: SpecCase[];
  assets: Record<string, SpecAsset>;
}

export interface ExportOptions {
  tasks?: string;
  delegates?: string;
  smallModelsOnly?: boolean;
  outPath?: string;
}

function hasValidSpecDir(dir: string): boolean {
  return (
    fs.existsSync(path.join(dir, 'spec.py')) &&
    fs.existsSync(path.join(dir, 'verify_observations.py')) &&
    fs.existsSync(path.join(dir, 'spec', 'index.json'))
  );
}

/**
 * Resolves `mediapipe-samples/.github/scripts/release_validate/` in priority order:
 *   1. `MEDIAPIPE_SPEC_DIR` environment variable
 *   2. Sibling checkout (`../mediapipe-samples/.github/scripts/release_validate`)
 *   3. Cached sparse clone in `.cache/mediapipe-samples` (pinnable via `MEDIAPIPE_SPEC_REF`)
 */
export function resolveSpecDir(): string {
  const envDir = process.env.MEDIAPIPE_SPEC_DIR?.trim();
  if (envDir) {
    const resolved = path.resolve(envDir);
    if (!hasValidSpecDir(resolved)) {
      throw new Error(`MEDIAPIPE_SPEC_DIR does not contain a valid release_validate spec: ${resolved}`);
    }
    return resolved;
  }

  const siblingDir = path.resolve(REPO_DIR, '..', 'mediapipe-samples', SPEC_SUBPATH);
  if (hasValidSpecDir(siblingDir)) {
    return siblingDir;
  }

  const cloneDir = path.join(DEFAULT_CACHE_DIR, 'mediapipe-samples');
  const cachedSpecDir = path.join(cloneDir, SPEC_SUBPATH);
  const specRef = process.env.MEDIAPIPE_SPEC_REF?.trim() || '';
  const refMarker = path.join(cloneDir, '.spec-ref');

  const alreadyValid =
    hasValidSpecDir(cachedSpecDir) &&
    (!specRef || (fs.existsSync(refMarker) && fs.readFileSync(refMarker, 'utf8').trim() === specRef));

  if (!alreadyValid) {
    fs.mkdirSync(DEFAULT_CACHE_DIR, { recursive: true });
    if (!fs.existsSync(path.join(cloneDir, '.git'))) {
      fs.rmSync(cloneDir, { recursive: true, force: true });
      const cloneArgs = ['clone', '--filter=blob:none', '--sparse', '--depth=1'];
      if (specRef && !/^[0-9a-f]{7,40}$/i.test(specRef)) {
        cloneArgs.push('--branch', specRef);
      }
      cloneArgs.push(SPEC_REPO_URL, cloneDir);
      execFileSync('git', cloneArgs, { stdio: 'inherit' });
      execFileSync('git', ['-C', cloneDir, 'sparse-checkout', 'set', SPEC_SUBPATH.replace(/\\/g, '/')], {
        stdio: 'inherit',
      });
    }
    if (specRef) {
      execFileSync('git', ['-C', cloneDir, 'fetch', '--depth=1', 'origin', specRef], { stdio: 'inherit' });
      execFileSync('git', ['-C', cloneDir, 'checkout', '--detach', 'FETCH_HEAD'], { stdio: 'inherit' });
      fs.writeFileSync(refMarker, `${specRef}\n`, 'utf8');
    } else if (!fs.existsSync(refMarker)) {
      fs.writeFileSync(refMarker, 'HEAD\n', 'utf8');
    }
  }

  if (!hasValidSpecDir(cachedSpecDir)) {
    throw new Error(`Sparse clone of mediapipe-samples is missing ${SPEC_SUBPATH}: ${cachedSpecDir}`);
  }
  return cachedSpecDir;
}

/**
 * Exports the web platform spec cases and pinned asset table using `spec.py`.
 * Calls `spec.export()` directly via Python so it works on both full checkouts
 * and sparse checkouts (where Python/Android/iOS `examples/` folders are absent).
 */
export function exportWebCases(options: ExportOptions = {}): ExportedSpec {
  const specDir = resolveSpecDir();
  const outPath = path.resolve(options.outPath || path.join(DEFAULT_CACHE_DIR, 'cases.json'));
  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const tasks = options.tasks ?? process.env.TASK_FILTER ?? '';
  const delegates = options.delegates ?? process.env.DELEGATES ?? 'CPU,GPU';
  const includeLarge = !(options.smallModelsOnly ?? process.env.INCLUDE_LARGE_MODELS === 'false');

  const pyScript = `
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import spec
task_filter = sys.argv[2]
delegates = [d.strip().upper() for d in sys.argv[3].split(',') if d.strip()]
include_large = sys.argv[4] == 'true'
out_path = sys.argv[5]
unknown = [d for d in delegates if d not in spec.DELEGATES] + spec.unknown_task_filters(task_filter)
if unknown or not delegates:
  raise SystemExit(f"unknown in --tasks or --delegates: {', '.join(unknown) or 'no delegate'}")
exported = spec.export('web', task_filter, delegates, include_large)
with open(out_path, 'w', encoding='utf-8') as f:
  json.dump(exported, f, indent=1, ensure_ascii=False)
  f.write('\\n')
`;

  execFileSync(
    'python3',
    ['-c', pyScript, specDir, tasks, delegates, includeLarge ? 'true' : 'false', outPath],
    { stdio: 'inherit' }
  );
  return JSON.parse(fs.readFileSync(outPath, 'utf8')) as ExportedSpec;
}

/** Loads an already-exported `cases.json` (if `MEDIAPIPE_SPEC_CASES` is set) or exports a fresh one. */
export function loadOrExportWebCases(options: ExportOptions = {}): ExportedSpec {
  const envCases = process.env.MEDIAPIPE_SPEC_CASES?.trim();
  if (envCases && fs.existsSync(envCases)) {
    return JSON.parse(fs.readFileSync(envCases, 'utf8')) as ExportedSpec;
  }
  return exportWebCases(options);
}

/** Direct download URL of a pinned spec asset (explicit URL or pinned HF revision). */
export function assetDownloadUrl(entry: SpecAsset): string {
  if (entry.url) return entry.url;
  if (entry.repo && entry.file && entry.revision) {
    return `https://huggingface.co/${entry.repo}/resolve/${entry.revision}/${entry.file}`;
  }
  throw new Error(`Invalid spec asset entry: ${JSON.stringify(entry)}`);
}

function verifyFileHashAndSize(filePath: string, expectedSha256: string, expectedBytes: number): boolean {
  if (!fs.existsSync(filePath)) return false;
  const stat = fs.statSync(filePath);
  if (stat.size !== expectedBytes) return false;
  const hash = crypto.createHash('sha256');
  const buf = fs.readFileSync(filePath);
  hash.update(buf);
  return hash.digest('hex') === expectedSha256;
}

function downloadWithRedirects(url: string, destPath: string, maxRedirects = 8): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = (currentUrl: string, redirectsLeft: number) => {
      const client = currentUrl.startsWith('http://') ? http : https;
      client
        .get(currentUrl, (response) => {
          const status = response.statusCode ?? 0;
          if (status >= 300 && status < 400 && response.headers.location) {
            response.resume();
            if (redirectsLeft <= 0) {
              reject(new Error(`Too many redirects downloading ${url}`));
              return;
            }
            request(new URL(response.headers.location, currentUrl).href, redirectsLeft - 1);
            return;
          }
          if (status !== 200) {
            response.resume();
            reject(new Error(`HTTP ${status} downloading ${url}`));
            return;
          }
          const tmpPath = `${destPath}.${process.pid}.${Date.now()}.tmp`;
          const stream = fs.createWriteStream(tmpPath);
          response.pipe(stream);
          stream.on('finish', () => {
            stream.close(() => {
              try {
                fs.renameSync(tmpPath, destPath);
                resolve();
              } catch (err) {
                fs.rmSync(tmpPath, { force: true });
                reject(err);
              }
            });
          });
          stream.on('error', (err) => {
            fs.rmSync(tmpPath, { force: true });
            reject(err);
          });
        })
        .on('error', reject);
    };
    request(url, maxRedirects);
  });
}

/**
 * Ensures `name` is present in `assetsDir` and matches the pinned SHA-256 and
 * byte size from `cases.json`. Re-downloads if missing or corrupted.
 */
export async function ensureAsset(
  name: string,
  entry: SpecAsset,
  assetsDir = process.env.MEDIAPIPE_ASSETS_DIR || DEFAULT_ASSETS_DIR
): Promise<string> {
  fs.mkdirSync(assetsDir, { recursive: true });
  const filePath = path.join(assetsDir, name);
  if (verifyFileHashAndSize(filePath, entry.sha256, entry.bytes)) {
    return filePath;
  }
  const url = assetDownloadUrl(entry);
  console.log(`Downloading pinned asset ${name} (${entry.bytes} B)...`);
  await downloadWithRedirects(url, filePath);
  if (!verifyFileHashAndSize(filePath, entry.sha256, entry.bytes)) {
    const actualSize = fs.existsSync(filePath) ? fs.statSync(filePath).size : -1;
    fs.rmSync(filePath, { force: true });
    throw new Error(
      `Checksum/size mismatch for ${name}: expected ${entry.bytes} bytes / sha256=${entry.sha256}, got ${actualSize} bytes`
    );
  }
  return filePath;
}

/** Collects all `kind === 'input'` asset names referenced by `cases`. */
export function requiredInputAssets(exported: ExportedSpec): string[] {
  const needed = new Set<string>();
  for (const tc of exported.cases) {
    for (const step of tc.steps || []) {
      if (step.image) needed.add(step.image);
      if (step.audio) needed.add(step.audio);
      for (const item of step.pair || []) {
        if (item.image) needed.add(item.image);
      }
    }
    for (const img of tc.index?.images || []) {
      needed.add(img);
    }
  }
  return [...needed].filter((name) => exported.assets[name]?.kind === 'input').sort();
}

/**
 * Small model assets intercepted locally by `tests/ui/` specs to avoid network
 * flakiness and to test custom `.tflite` uploads. Every URL, byte size, and
 * SHA-256 comes from `cases.json` rather than hardcoded URLs.
 */
export const UI_TEST_MODEL_ASSETS = [
  'efficientdet_lite0_float32.tflite',
  'efficientdet_lite2_float32.tflite',
  'deeplab_v3.tflite',
  'hair_segmenter.tflite',
  'yamnet.tflite',
  'bert_classifier.tflite',
  'average_word_classifier.tflite',
  'blaze_face_short_range.tflite',
  'language_detector.tflite',
  'universal_sentence_encoder.tflite',
] as const;

/** Downloads and verifies all pinned input assets (plus small UI test models when requested). */
export async function ensureSpecAssets(
  exported: ExportedSpec,
  {
    assetsDir = process.env.MEDIAPIPE_ASSETS_DIR || DEFAULT_ASSETS_DIR,
    includeUiModels = true,
  }: { assetsDir?: string; includeUiModels?: boolean } = {}
): Promise<string> {
  const names = new Set<string>(requiredInputAssets(exported));
  if (includeUiModels) {
    for (const name of UI_TEST_MODEL_ASSETS) {
      if (exported.assets[name]) names.add(name);
    }
  }
  // Download with bounded concurrency so CDN requests stay reliable.
  const queue = [...names];
  const concurrency = 4;
  await Promise.all(
    Array.from({ length: Math.min(concurrency, queue.length) }, async () => {
      while (queue.length > 0) {
        const name = queue.shift()!;
        await ensureAsset(name, exported.assets[name], assetsDir);
      }
    })
  );
  return assetsDir;
}
