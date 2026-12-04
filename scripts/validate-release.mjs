#!/usr/bin/env node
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

/**
 * Orchestrates MediaPipe Web release validation against the single JSON spec in
 * `google-ai-edge/mediapipe-samples`:
 *
 *   1. Optionally injects RC `.tgz` tarballs and runs `pnpm run build` + WASM verification.
 *   2. Resolves `mediapipe-samples/.github/scripts/release_validate/` and exports `cases.json`.
 *   3. Runs `playwright test tests/spec-validation.spec.ts` against `vite preview` (production `dist/`),
 *      writing `observations.json`.
 *   4. Judges `observations.json` via `verify_observations.py` from `mediapipe-samples` and generates
 *      the unified HTML/Markdown/JSON report.
 */

import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_DIR = path.resolve(__dirname, '..');
const CACHE_DIR = path.join(REPO_DIR, '.cache');
const SPEC_REPO_URL = 'https://github.com/google-ai-edge/mediapipe-samples.git';
const SPEC_SUBPATH = path.join('.github', 'scripts', 'release_validate');

function parseArgs(argv) {
  const opts = {
    tasks: '',
    delegates: 'CPU,GPU',
    gpu: 'hardware',
    channel: process.env.PLAYWRIGHT_CHANNEL?.trim() || '',
    smallModelsOnly: false,
    skipBuild: false,
    allowUnconfirmedGpu: false,
    requireHardwareGpu: false,
    tarballsDir: '',
    reportDir: path.join(REPO_DIR, 'release-validation-report-web'),
    assetsDir: path.join(REPO_DIR, 'tests', 'assets'),
    userDataDir: path.resolve(
      process.env.MEDIAPIPE_USER_DATA_DIR?.trim() || path.join(os.tmpdir(), 'mp-release-chrome-profile')
    ),
    port: 4174,
    specDir: '',
    specRef: '',
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--') continue;
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    if (a === '--help' || a === '-h') opts.help = true;
    else if (a === '--tasks') opts.tasks = next();
    else if (a === '--delegates') opts.delegates = next();
    else if (a === '--gpu') opts.gpu = next();
    else if (a === '--channel') opts.channel = next().trim();
    else if (a === '--small-models-only') opts.smallModelsOnly = true;
    else if (a === '--skip-build') opts.skipBuild = true;
    else if (a === '--allow-unconfirmed-gpu') opts.allowUnconfirmedGpu = true;
    else if (a === '--require-hardware-gpu') opts.requireHardwareGpu = true;
    else if (a === '--tarballs-dir') opts.tarballsDir = path.resolve(next());
    else if (a === '--report-dir') opts.reportDir = path.resolve(next());
    else if (a === '--assets-dir') opts.assetsDir = path.resolve(next());
    else if (a === '--user-data-dir') opts.userDataDir = path.resolve(next());
    else if (a === '--port') opts.port = Number(next());
    else if (a === '--spec-dir') opts.specDir = path.resolve(next());
    else if (a === '--spec-ref') opts.specRef = next();
    else throw new Error(`Unknown option: ${a}`);
  }
  return opts;
}

function printHelp() {
  console.log(`Usage: node scripts/validate-release.mjs [options]

Options:
  --tasks <list>              Comma-separated domain, task, or domain/task filters (default: all)
  --delegates <list>          Comma-separated delegates: CPU,GPU (default: CPU,GPU)
  --gpu <hardware|software>   Chrome GPU mode (default: hardware)
  --channel <name>            Playwright browser channel (e.g. chrome-for-testing, chromium; default: $PLAYWRIGHT_CHANNEL)
  --require-hardware-gpu      Fail if Chrome does not expose a hardware WebGL/WebGPU adapter
  --small-models-only         Skip large models (@large)
  --skip-build                Reuse existing dist/ instead of running build
  --allow-unconfirmed-gpu     Do not fail GPU cases lacking GPU audit evidence
  --tarballs-dir <dir>        Directory of RC @mediapipe/*.tgz tarballs to inject before build
  --report-dir <dir>          Output directory for verify_observations.py report
  --assets-dir <dir>          Directory for pinned spec input assets (default: tests/assets)
  --user-data-dir <dir>       Persistent Chrome profile dir (default: $MEDIAPIPE_USER_DATA_DIR or tmpdir)
  --port <num>                Local preview server port (default: 4174)
  --spec-dir <dir>            Path to mediapipe-samples/.github/scripts/release_validate
  --spec-ref <ref>            Git branch/tag/SHA of google-ai-edge/mediapipe-samples to fetch
`);
}

function hasValidSpecDir(dir) {
  return (
    fs.existsSync(path.join(dir, 'spec.py')) &&
    fs.existsSync(path.join(dir, 'verify_observations.py')) &&
    fs.existsSync(path.join(dir, 'spec', 'index.json'))
  );
}

function resolveSpecDir(explicitDir, explicitRef) {
  const envDir = explicitDir || process.env.MEDIAPIPE_SPEC_DIR?.trim() || '';
  if (envDir) {
    const resolved = path.resolve(envDir);
    if (!hasValidSpecDir(resolved)) {
      throw new Error(`Spec directory is invalid: ${resolved}`);
    }
    return resolved;
  }

  const siblingDir = path.resolve(REPO_DIR, '..', 'mediapipe-samples', SPEC_SUBPATH);
  if (hasValidSpecDir(siblingDir)) {
    return siblingDir;
  }

  const cloneDir = path.join(CACHE_DIR, 'mediapipe-samples');
  const cachedSpecDir = path.join(cloneDir, SPEC_SUBPATH);
  const specRef = explicitRef || process.env.MEDIAPIPE_SPEC_REF?.trim() || '';
  const refMarker = path.join(cloneDir, '.spec-ref');

  const alreadyValid =
    hasValidSpecDir(cachedSpecDir) &&
    (!specRef || (fs.existsSync(refMarker) && fs.readFileSync(refMarker, 'utf8').trim() === specRef));

  if (!alreadyValid) {
    fs.mkdirSync(CACHE_DIR, { recursive: true });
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
    throw new Error(`Sparse clone missing ${SPEC_SUBPATH}: ${cachedSpecDir}`);
  }
  return cachedSpecDir;
}

function exportWebCases(specDir, { tasks, delegates, smallModelsOnly, outPath }) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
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
print(f"Exported {len(exported['cases'])} web spec cases to {out_path}")
`;
  execFileSync(
    'python3',
    ['-c', pyScript, specDir, tasks, delegates, smallModelsOnly ? 'false' : 'true', outPath],
    { stdio: 'inherit' }
  );
  return JSON.parse(fs.readFileSync(outPath, 'utf8'));
}

function run(cmd, args, { env = process.env, allowFail = false } = {}) {
  const res = spawnSync(cmd, args, { cwd: REPO_DIR, env, stdio: 'inherit' });
  if (res.error) throw res.error;
  if (!allowFail && res.status !== 0) {
    process.exit(res.status ?? 1);
  }
  return res.status ?? 0;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return;
  }

  if (opts.tarballsDir) {
    console.log(`Installing RC tarballs from ${opts.tarballsDir}...`);
    const pm = fs.existsSync(path.join(REPO_DIR, 'pnpm-lock.yaml')) ? 'pnpm' : 'npm';
    run('node', ['.github/scripts/release_validate/tarballs.mjs', 'apply-overrides', '--staged-dir', opts.tarballsDir]);
    run(pm, ['install', '--no-frozen-lockfile']);
    run('node', ['.github/scripts/release_validate/tarballs.mjs', 'verify-installed', '--staged-dir', opts.tarballsDir]);
  }

  if (!opts.skipBuild) {
    console.log('Building production bundle (dist/)...');
    const pm = fs.existsSync(path.join(REPO_DIR, 'pnpm-lock.yaml')) ? 'pnpm' : 'npm';
    run(pm, ['run', 'build']);
  }
  run('node', ['.github/scripts/release_validate/tarballs.mjs', 'verify-wasm', '--check-dist']);

  const specDir = resolveSpecDir(opts.specDir, opts.specRef);
  console.log(`Using shared validation spec at: ${specDir}`);

  fs.mkdirSync(CACHE_DIR, { recursive: true });
  const casesPath = path.join(CACHE_DIR, 'cases.json');
  const observationsPath = path.join(CACHE_DIR, 'observations.json');
  const outputsDir = path.join(CACHE_DIR, 'outputs');
  fs.rmSync(observationsPath, { force: true });
  fs.rmSync(outputsDir, { recursive: true, force: true });
  fs.mkdirSync(outputsDir, { recursive: true });

  const exported = exportWebCases(specDir, {
    tasks: opts.tasks,
    delegates: opts.delegates,
    smallModelsOnly: opts.smallModelsOnly,
    outPath: casesPath,
  });
  if (!exported.cases.length) {
    throw new Error(`No cases matched --tasks "${opts.tasks}" --delegates "${opts.delegates}"`);
  }

  const baseUrl = `http://127.0.0.1:${opts.port}/mediapipe-samples-web/`;
  const env = {
    ...process.env,
    MEDIAPIPE_SPEC_DIR: specDir,
    MEDIAPIPE_SPEC_CASES: casesPath,
    MEDIAPIPE_OBSERVATIONS_OUT: observationsPath,
    MEDIAPIPE_OUTPUTS_DIR: outputsDir,
    MEDIAPIPE_ASSETS_DIR: opts.assetsDir,
    MEDIAPIPE_USER_DATA_DIR: opts.userDataDir,
    MEDIAPIPE_ALLOW_UNCONFIRMED_GPU: opts.allowUnconfirmedGpu ? '1' : '0',
    MEDIAPIPE_REQUIRE_HARDWARE_GPU: opts.requireHardwareGpu ? '1' : '0',
    RELEASE_VALIDATION_GPU: opts.gpu,
    PLAYWRIGHT_CHANNEL: opts.channel,
    PLAYWRIGHT_USE_PREVIEW: '1',
    PLAYWRIGHT_PREVIEW_PORT: String(opts.port),
    PLAYWRIGHT_BASE_URL: baseUrl,
  };

  console.log(
    `Running ${exported.cases.length} spec cases via Playwright (gpu=${opts.gpu}${opts.channel ? `, channel=${opts.channel}` : ''})...`
  );
  const pwBin = path.join(REPO_DIR, 'node_modules', '.bin', process.platform === 'win32' ? 'playwright.cmd' : 'playwright');
  const pwExit = run(pwBin, ['test', 'tests/spec-validation.spec.ts', '--project=spec-validation'], {
    env,
    allowFail: true,
  });

  if (!fs.existsSync(observationsPath)) {
    console.error(`ERROR: Playwright did not produce ${observationsPath} (exit code ${pwExit})`);
    process.exit(pwExit || 1);
  }

  let hardwareGpuError = '';
  if (opts.requireHardwareGpu) {
    const obsDoc = JSON.parse(fs.readFileSync(observationsPath, 'utf8'));
    const webgl = (obsDoc.environment?.webglRenderer || '').trim();
    const webgpu = (obsDoc.environment?.webgpuAdapter || '').trim();
    if (
      !webgl ||
      /swiftshader|llvmpipe|software|unavailable/i.test(webgl) ||
      !webgpu ||
      /\(software\)|unavailable|error:/i.test(webgpu)
    ) {
      hardwareGpuError = `ERROR: --require-hardware-gpu failed: webglRenderer="${webgl}", webgpuAdapter="${webgpu}"`;
      console.error(hardwareGpuError);
    }
  }

  const verifyArgs = [
    path.join(specDir, 'verify_observations.py'),
    observationsPath,
    '--delegates',
    opts.delegates,
    '--assets-dir',
    opts.assetsDir,
    '--report-dir',
    opts.reportDir,
  ];
  if (opts.tasks) verifyArgs.push('--tasks', opts.tasks);
  if (opts.smallModelsOnly) verifyArgs.push('--small-models-only');
  if (opts.allowUnconfirmedGpu) verifyArgs.push('--allow-unconfirmed-gpu');

  console.log('Judging observations with verify_observations.py...');
  const verifyExit = run('python3', verifyArgs, { env, allowFail: true });

  fs.mkdirSync(opts.reportDir, { recursive: true });
  const stagedCasesDir = path.join(outputsDir, 'cases');
  if (fs.existsSync(stagedCasesDir)) {
    fs.cpSync(stagedCasesDir, path.join(opts.reportDir, 'cases'), { recursive: true });
  }
  fs.copyFileSync(observationsPath, path.join(opts.reportDir, 'observations.json'));

  if (hardwareGpuError) {
    process.exit(1);
  }
  if (verifyExit !== 0) {
    process.exit(verifyExit);
  }
  if (pwExit !== 0) {
    console.error(`Playwright exited with code ${pwExit} even though verify_observations.py passed.`);
    process.exit(pwExit);
  }
}

main();
