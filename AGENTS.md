# AGENTS.md — MediaPipe Web Samples Engineering Guide

This guide helps coding agents build, modify, test, and maintain the MediaPipe Web Tasks demo app, Playwright test suites, release validation harness, and CI workflows in `google-ai-edge/mediapipe-samples-web`.

> **Contribution note (`CONTRIBUTING.md`):** External pull requests are primarily for bug fixes, UI improvements, and documentation fixes (Google CLA required). New tasks, models, and runtime changes should follow the conventions and cross-repo validation checklists below.

---

## 1. Repository Layout

| Path | Purpose |
|---|---|
| `index.html`, `src/main.ts` | Single-page app entry point, app shell, and serialized hash router (`#/home`, `#/<domain>/<task>`). |
| `src/tasks/` | Task controllers (`setup<Task>(container)` / `cleanup<Task>()`), one per demo (plus `decision-maker-{json,text,vision}.ts` helpers). |
| `src/templates/` | HTML templates imported as raw strings (`?raw`) by task controllers. |
| `src/workers/` | Dedicated ES module Web Workers (`*.worker.ts`) running MediaPipe WASM/WebGL2/WebGPU inference off the main thread, plus `base-worker.ts`, `mask-stats.ts`, and `litertlm-file-name-workaround.ts`. |
| `src/components/` | Shared task base classes (`base-task.ts`, `base-vision-task.ts`, `base-audio-task.ts`, `base-text-task.ts`), persistent shared runtimes (`decision-runtime.ts`, `retrieval-runtime.ts`), Cache API model store (`model-cache.ts`), shared hosted model catalog (`model-registry.ts`), `model-selector.ts`, `media-manager.ts`, `inference-timer.ts`, and `test-hooks.ts`. |
| `src/ui/` | Global navigation chrome: `sidebar.ts`, `mobile-nav.ts`, `banner.ts`, `cover-page.ts`. |
| `public/` | Static sample images/media (`dog.jpg`, etc.). `public/wasm/` is generated at dev/build time by `copy-wasm.js` and git-ignored. |
| `copy-wasm.js`, `vite.config.ts` | Copies WASM/JS loader files from all 5 `@mediapipe/tasks-*` packages into `public/wasm/`, configures COOP/COEP headers, excludes MediaPipe packages from Vite dep pre-bundling, and serves `LOCAL_MODELS_DIR` in dev. |
| `tests/ui/` | 18 Playwright UI/layout/interaction spec files (71 tests) covering controls, mobile viewports, model caching/autoloading, custom uploads, overlays, and visual regression (`tests/__snapshots__/`). |
| `tests/spec-validation.spec.ts`, `tests/lib/` | Playwright runner (`task-drivers.ts`, `spec-source.ts`, `spec-verifier.ts`, `gpu-audit.ts`, `fake-media.ts`, `observations-reporter.ts`) executing the shared cross-platform JSON validation spec from `google-ai-edge/mediapipe-samples`. |
| `scripts/validate-release.mjs` | End-to-end release validation orchestrator (optional RC `.tgz` injection, production build, `vite preview`, Playwright spec run, and `verify_observations.py` report generation). |
| `.github/workflows/` | 3 GitHub Actions workflows: `deploy.yaml`, `release-validation.yaml`, and `update-dependencies.yaml`. |
| `.github/scripts/release_validate/` | `tarballs.mjs` helper for validating and downloading RC `@mediapipe/*.tgz` tarballs from GCS. |

### Task Inventory (`src/main.ts` Routes)

There are **22 interactive demo routes** across **5 domains** (all backed by `@mediapipe/tasks-*` npm packages):

| Domain | Package | Hash Routes (`#/<domain>/<task>`) | Execution & Delegate Notes |
|---|---|---|---|
| **Vision (11)** | `@mediapipe/tasks-vision` | `face_detector`, `face_landmarker`, `gesture_recognizer`, `hand_landmarker`, `holistic_landmarker`, `image_classifier`, `image_embedder`, `image_segmenter`, `interactive_segmenter`, `object_detector`, `pose_landmarker` | Dedicated worker per task (`BaseVisionTask` + `BaseWorker`); supports `CPU` and `GPU` (WebGL2). |
| **Audio (3)** | `@mediapipe/tasks-audio` | `audio_classifier`, `audio_transcriber`, `text_to_speech` | Dedicated workers. `audio_classifier` (YAMNet) is **CPU-only** on Web. `audio_transcriber` (Parakeet) and `text_to_speech` (Kokoro/PocketTTS/Phonon) use LiteRT-LM; models with `supportsGpu: false` lock to `CPU`. |
| **Text (3)** | `@mediapipe/tasks-text` | `language_detector`, `text_classifier`, `text_embedder` | Dedicated workers (`BaseTextTask` + `BaseWorker`); **CPU-only** on Web (`#delegate-select` disabled & locked to `CPU`). (`text_proofreader` and `text_summarizer` from `mediapipe-samples` are not yet on Web.) |
| **Retrieval (2)** | `@mediapipe/tasks-retrieval` | `semantic_retriever`, `universal_embedder` | Runs on the **main thread** via shared persistent `src/components/retrieval-runtime.ts` (EmbeddingGemma LiteRT-LM models, WebGPU/CPU). |
| **Decision (3)** | `@mediapipe/tasks-decision` | `decision_maker`, `id_photo`, `dino_game` | Runs in a **shared persistent worker** (`src/components/decision-runtime.ts` + `decision-maker.worker.ts`) reused across all three pages. `id_photo` and `dino_game` are Web-only showcase tasks that also have specs in `mediapipe-samples`. |

---

## 2. Universal Rules & Fast Verification

1. **License headers**: Include the Apache 2.0 header (`Copyright 2026 The MediaPipe Authors.`) on all new `.ts`, `.js`, `.mjs`, and `.css` files.
2. **Package manager & toolchain**:
   - Always use **`pnpm`** (`packageManager: "pnpm@9.0.0"`, Node 20+). Never introduce `package-lock.json` or `yarn.lock`.
   - TypeScript (`tsconfig.json`) runs with `strict: true`, `noUnusedLocals: true`, `noUnusedParameters: true`, `noFallthroughCasesInSwitch: true`.
   - Prettier (`.prettierrc`: single quotes, semicolons, `es5` trailing commas, `printWidth: 120`, `tabWidth: 2`) is enforced on staged `src/**/*.{ts,html,css}` files via `husky` + `lint-staged`.
3. **Never commit binaries or generated artifacts**: `dist/`, `public/wasm/`, `public/js/`, `tests/assets/`, `.cache/`, `playwright-report/`, `test-results/`, and `release-validation-report*/` are git-ignored. Do not commit `.tflite`, `.task`, `.litertlm`, `.wasm`, or downloaded test inputs.
4. **Keep worker-imported modules DOM-free**: `src/components/model-cache.ts`, `src/components/model-registry.ts`, `src/workers/mask-stats.ts`, and all `src/workers/*.worker.ts` files run in `DedicatedWorkerGlobalScope` and must never reference `window` or `document`.
5. **Share hosted model definitions**: Any LiteRT-LM model used by more than one task (e.g. `EmbeddingGemma-2`, `Laya S256`) must be defined once in `src/components/model-registry.ts` and fetched via `openModelStream()` / `fetchModelBytes()` from `src/components/model-cache.ts` so the Cache API (`mediapipe-models-v1`) shares downloads across routes.
6. **Honest GPU delegation & CPU-only locks**:
   - Tasks or models that do not support GPU delegation on Web (`audio_classifier`, all `text/*` tasks, and `HostedModel` entries with `supportsGpu: false` such as PocketTTS / Phonon) must lock `#delegate-select` to `CPU` (disabled, single `CPU` option).
   - Never silently pass a GPU validation case on CPU: `tests/lib/gpu-audit.ts` verifies actual WebGL2 ML draw calls (`webglMlDrawCalls > 0`) or WebGPU compute dispatches + submits (`webgpuDispatches > 0 && webgpuSubmits > 0`), and `DELEGATE_FALLBACK` messages from workers are treated as GPU failures during spec validation.
7. **Always run fast checks before opening a PR**:

```bash
# Type-check and production build (also copies WASM assets via prebuild):
pnpm exec tsc --noEmit
pnpm run build

# Format src/ files (matches husky lint-staged hook):
pnpm run format

# Run fast UI test suite (~1.5-3 min) or a single spec file:
pnpm run test:ui
pnpm exec playwright test tests/ui/object-detector.spec.ts

# Run a single shared-spec validation case (CPU or GPU):
pnpm exec playwright test --project=spec-validation --grep "vision/object_detector efficientdet_lite0_float32 image"
```

---

## 3. Web App Architecture (`src/`)

### Routing, Lifecycle & Global Navigation (`src/main.ts`, `src/ui/`)
- **Serialized hash router (`src/main.ts`)**: `router()` chains `applyRoute()` onto a module-level `routing` promise so an async `setup(mainContent)` always finishes before `currentCleanup()` runs on a subsequent navigation. Never bypass this serialization, or two workers can load the same model concurrently.
- **Cleanup contract**: Every task exports `setup<Task>(container: HTMLElement)` and `cleanup<Task>()`. `window.cleanupActiveTask()` is exposed globally for Playwright `afterEach` hooks to prevent worker/camera leaks between tests.
- **5 navigation registration points**: Adding or renaming a route requires keeping all five in sync (verified by `tests/ui/e2e.spec.ts` and `tests/ui/mobile.spec.ts`):
  1. `src/main.ts` (`routes` map)
  2. `src/ui/sidebar.ts` (desktop & drawer nav links)
  3. `src/ui/mobile-nav.ts` (`#mobile-task-select` `<option>` list)
  4. `src/ui/banner.ts` (`TASK_BANNER_LINKS` docs, GitHub source, Android/iOS/Python links, StackBlitz URL)
  5. `src/ui/cover-page.ts` (home page domain cards)

### Task & Worker Patterns (`src/components/`, `src/tasks/`, `src/workers/`)
- **Standard tasks (`BaseTask` + `BaseWorker<T>`)**:
  - `BaseTask` wires `#status-message`, `#delegate-select`, `ModelSelector`, `InferenceTimer`, and worker message handling (`LOAD_PROGRESS`, `INIT_DONE`, `MODEL_CACHED`, `DELEGATE_FALLBACK`, `ERROR`).
  - Domain base classes (`BaseVisionTask`, `BaseAudioTask`, `BaseTextTask`) layer standard media controls (image upload, webcam toggle `#webcamButton`, audio mic `#recordButton` / file upload, text inputs).
  - `BaseWorker<T>` serializes incoming messages (`isProcessing` queue), loads WASM via `loadWasmModule(basePath, fileName)` using `import(/* @vite-ignore */ url)`, and posts `INIT_DONE` with the actual `{ modelName, delegate }` in use.
  - **Query-param delegate override**: Tasks support `?delegate=CPU#/...` and `?delegate=GPU#/...` before the hash so tests can start directly on a requested delegate without triggering an unwanted initial load on the other delegate.
- **Shared persistent runtimes (large LiteRT-LM models)**:
  - `src/components/decision-runtime.ts` owns the `decision-maker.worker.ts` instance and loaded model across `#/decision/decision_maker`, `#/decision/id_photo`, and `#/decision/dino_game`. Pages subscribe on setup and unsubscribe on cleanup; they never terminate the worker.
  - `src/components/retrieval-runtime.ts` owns `UniversalEmbedder` / `SemanticRetriever` on the main thread across `#/retrieval/universal_embedder` and `#/retrieval/semantic_retriever`.
- **Per-model auto-load (`ModelSelector`)**:
  - Small models auto-download and initialize when a route opens.
  - Large models wait in `"Model not loaded"` until the user clicks `"Initialize Task"` (or auto-load immediately if already present in `mediapipe-models-v1`). Tested by `tests/ui/model-autoload.spec.ts` and `tests/ui/model-cache.spec.ts`.

### WASM Loading, Headers & Vite Config (`copy-wasm.js`, `vite.config.ts`)
- **`base: '/mediapipe-samples-web/'`**: Set in `vite.config.ts` for GitHub Pages deployment. Always construct asset/WASM URLs relative to `import.meta.env.BASE_URL` rather than hardcoded `/` paths.
- **WASM asset copying (`copy-wasm.js`)**: Copies all files alongside `<domain>_wasm_internal.js` from each of the 5 `@mediapipe/tasks-*` packages into `public/wasm/`. Runs automatically via `predev`, `prebuild`, and `mediapipeWasmPlugin()`. If adding a new `@mediapipe/tasks-*` package, add it to both `copy-wasm.js` (`targets`) and `vite.config.ts` (`optimizeDeps.exclude`).
- **COOP/COEP headers**: Both `vite` dev and `vite preview` send `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: cross-origin` (required for WASM pthreads / `SharedArrayBuffer`).
- **Local dev models (`LOCAL_MODELS_DIR`)**: Setting `LOCAL_MODELS_DIR` in `.env.local` or the environment exposes files at `/mediapipe-samples-web/local-models/<filename>` during `pnpm dev` (dev-only).

### Read-Only Validation Hooks (`src/components/test-hooks.ts`)
- Tasks call `publishTestResult(task, () => ({ ... }))` in their existing result handler.
- Completely inert unless `navigator.webdriver === true` (`isTestHookEnabled()`). Never trigger inference or modify DOM state inside a hook callback.
- Records are stored in `window.__mpTestResults` (`seq`, `results[task]`, and bounded `history[task]` up to 100 entries) so `tests/lib/task-drivers.ts` can wait for `seq > seqBefore` and verify exact outputs without scraping rendered UI text.
- Preserve existing `modelName` / `delegate` metadata in published payloads—`task-drivers.ts` uses `fromLoadedModel(payload)` to ignore stale results from an earlier model/delegate load.

---

## 4. Playwright Testing Architecture (`tests/`, `playwright.config.ts`)

`playwright.config.ts` defines a single-worker (`workers: 1`, `fullyParallel: false`) setup with **two projects**:

| Project | Test Files | Browser & Server | Purpose |
|---|---|---|---|
| `ui` | `tests/ui/*.spec.ts` (18 files, 71 tests) | Playwright Chromium (`--headless=new` + SwiftShader) against Vite dev server (`127.0.0.1:5174`) | Verifies UI controls, sliders, tabs, mobile layout, nav sync, model autoload/cache, image overlay alignment, custom model uploads, and golden screenshot (`tests/__snapshots__/segmentation-cpu-explicit.png`). |
| `spec-validation` | `tests/spec-validation.spec.ts` (158 total spec cases: 104 `@small` + 54 `@large`) | Persistent Chrome/Chromium session managed by `SpecBrowserSession` (`tests/lib/task-drivers.ts`); supports Vite dev or `PLAYWRIGHT_USE_PREVIEW=1` (`vite preview` on `4174`) | Drives every task through the real UI against the shared JSON validation spec from `google-ai-edge/mediapipe-samples` and judges each case immediately via `SpecVerifierClient`. |

### Key Testing Modules (`tests/lib/`)
- **`tests/global-setup.ts` & `tests/lib/spec-source.ts`**:
  - Locates `mediapipe-samples/.github/scripts/release_validate/` via `MEDIAPIPE_SPEC_DIR`, a sibling checkout (`../mediapipe-samples`), or a sparse clone into `.cache/mediapipe-samples`.
  - Exports web cases via `spec.py export --platform web` and downloads SHA-256-verified pinned inputs (plus small models intercepted by `tests/ui/*.spec.ts` routes) into `tests/assets/`.
- **`tests/lib/task-drivers.ts`**:
  - `toWebModelSelectValue(domain, task, modelId)` maps canonical spec `modelId`s to web `<select>` option values (update when adding/renaming models).
  - `SpecBrowserSession` probes WebGL2/WebGPU capabilities, reuses a persistent Chrome profile across cases so large models remain cached, and relaunches only when fake camera/mic flags change or a capture session was used.
  - When `MEDIAPIPE_USER_DATA_DIR` is unset, the default temp profile directory is suffixed with `process.pid` (`mp-release-chrome-profile-${process.pid}`) so a restarted Playwright worker never deadlocks in `beforeAll` on a previous worker's Chrome profile lock.
- **`tests/lib/gpu-audit.ts`**:
  - Injects `GPU_EXECUTION_PROBE_SCRIPT` into main-thread pages (`context.addInitScript`) and dedicated worker bundles via `context.route(/\/(?:assets\/.*\.worker-[^/]+\.js|src\/workers\/.*\.worker\.ts(?:\?.*)?)$/)`.
  - Counts WebGL2 ML shaders/draw calls (`#version 300 es` ML kernels, excluding simple canvas/mask blits) and WebGPU compute pipelines/dispatches/submits, emitting `[__MP_GPU_AUDIT__]` snapshots on `INIT_DONE` and `*_RESULT` / `SYNTHESIS_DONE` / `AUDIO_CHUNK` / `DELEGATE_FALLBACK`.
- **`tests/lib/fake-media.ts`**:
  - Converts pinned JPEG/PNG test images into single-frame Y4M videos cached in `.cache/fake-media/` for `--use-file-for-fake-video-capture` and feeds pinned WAV files via `--use-file-for-fake-audio-capture`, so webcam/mic cases verify against the exact same ground truth as image/file cases.
- **`tests/lib/spec-verifier.ts`**:
  - Spawns a persistent `python3` subprocess importing `spec.py` and `policy.py` from `mediapipe-samples` so every Playwright test is judged directly against the shared ground-truth verifiers with zero duplicated verification logic.
- **`tests/lib/observations-reporter.ts`**:
  - Collects `mp-observation` and `mp-environment` test attachments and writes `.cache/observations.json` (or `MEDIAPIPE_OBSERVATIONS_OUT`) for `verify_observations.py`.
  - **Critical invariant**: Must implement `printsToStdio() { return false; }`, and `playwright.config.ts` must keep `'list'` in `reporter` (with `html` set to `{ open: 'never' }`). Without both, Playwright suppresses all console output in CI when `MEDIAPIPE_OBSERVATIONS_OUT` is unset.

### Useful Test Filtering & Debugging Commands

```bash
# Default test command (runs both ui + small spec-validation cases):
pnpm test

# UI tests only (uses Vite dev server):
pnpm run test:ui

# Small spec-validation cases split by delegate (matches deploy.yaml):
pnpm run build
PLAYWRIGHT_USE_PREVIEW=1 RELEASE_VALIDATION_GPU=software \
  pnpm exec playwright test --project=spec-validation --grep @cpu --grep-invert @large
PLAYWRIGHT_USE_PREVIEW=1 RELEASE_VALIDATION_GPU=software \
  pnpm exec playwright test --project=spec-validation --grep @gpu --grep-invert @large

# Point at a local google-ai-edge/mediapipe-samples checkout while editing specs:
MEDIAPIPE_SPEC_DIR=../mediapipe-samples/.github/scripts/release_validate \
  pnpm exec playwright test --project=spec-validation --grep "@face_detector"

# Use system Google Chrome instead of Playwright's bundled Chromium:
PLAYWRIGHT_CHANNEL=chrome pnpm exec playwright test tests/ui/audio-classifier.spec.ts
```

> **URL gotcha:** Several older `tests/ui/*.spec.ts` files call `page.goto('/#/...')` (leading slash), which works on the Vite dev server (`pnpm run test:ui`) but not under `PLAYWRIGHT_USE_PREVIEW=1` (where Vite preview strictly serves under `/mediapipe-samples-web/`). Prefer relative `'#/...'` or `'?delegate=CPU#/...'` in new UI tests, and run `ui` tests without `PLAYWRIGHT_USE_PREVIEW=1`.

---

## 5. Cross-Repo Release Validation (`scripts/validate-release.mjs`)

Web does **not** duplicate the release validation test spec or ground-truth verifiers. Both live in [`google-ai-edge/mediapipe-samples/.github/scripts/release_validate/`](https://github.com/google-ai-edge/mediapipe-samples/tree/main/.github/scripts/release_validate):
- `spec/index.json`, `spec/assets.json`, `spec/<domain>/<task>.json` define all 158 Web test cases (`104 @small` + `54 @large`, including Web-only `decision/id_photo` and `decision/dino_game`).
- `scripts/validate-release.mjs` (`pnpm run validate:release`) runs:
  1. Optional RC tarball injection (`--tarballs-dir <dir>` containing `@mediapipe/tasks-*.tgz`, downloaded via `.github/scripts/release_validate/tarballs.mjs`).
  2. Production build (`pnpm run build`, skipped with `--skip-build`) + WASM check.
  3. Spec export (`spec.py export --platform web`) → `.cache/cases.json`.
  4. `playwright test --project=spec-validation` against `vite preview` (`PLAYWRIGHT_USE_PREVIEW=1`) → `.cache/observations.json` + optional screenshots in `.cache/outputs/`.
  5. `verify_observations.py` → unified report in `release-validation-report-web/{index.html,report.md,status.json}`.

### Release Validation Commands

```bash
# Full validation (all 158 cases including @large WebGPU models, hardware GPU):
pnpm run validate:release

# Small models only on software SwiftShader (no hardware GPU needed):
pnpm run validate:release --small-models-only --gpu software

# Subset of domains/tasks/delegates against a local mediapipe-samples spec checkout:
pnpm run validate:release --spec-dir ../mediapipe-samples/.github/scripts/release_validate \
  --tasks vision/object_detector,audio/audio_classifier --delegates CPU,GPU

# Fail fast if Chrome does not expose a hardware WebGL/WebGPU adapter (used on GPU runners):
pnpm run validate:release --gpu hardware --require-hardware-gpu --channel chrome

# Validate release-candidate @mediapipe/*.tgz tarballs locally:
pnpm run validate:release --tarballs-dir /path/to/rc-tarballs --small-models-only
```

---

## 6. CI Workflows, Security (`zizmor`), & Dependency Updates (`.github/workflows/`)

| Workflow | Triggers | What It Runs |
|---|---|---|
| `deploy.yaml` | `push` (`main`), `pull_request` (`main`), `workflow_dispatch` | Runs 3 parallel test jobs on `ubuntu-latest`: `test-ui` (71 UI tests on Vite dev + Chromium, ~3m), `test-spec (cpu)` (55 CPU small spec cases on `vite preview` + Chrome, ~14m), and `test-spec (gpu)` (49 GPU small spec cases on `vite preview` + Chrome/SwiftShader, ~15m). Uploads `playwright-report` (+ `.cache/observations.json`) on failure. On non-PR runs (`push`/`workflow_dispatch`), `deploy` builds `dist/` and publishes to GitHub Pages. |
| `release-validation.yaml` | `workflow_dispatch` (`tasks`, `delegates`, `small_models_only`, `gpu_mode`, `allow_unconfirmed_gpu`, `spec_ref`, `tarballs_gcs_path`) | Runs `pnpm run validate:release` against the shared spec (with optional GCS RC tarballs), appends `report.md` to `$GITHUB_STEP_SUMMARY`, and uploads `release-validation-report-web` + `.cache/observations.json`. |
| `update-dependencies.yaml` | Daily `schedule` (00:00 UTC); `workflow_dispatch` (`mediapipe_version`, `merge_release_branch`) | When `mediapipe_version` is given (e.g. from Rapid release pipeline), validates semver, dynamically bumps only `@mediapipe/tasks-*` in `package.json` to `^<version>`, runs `pnpm install --no-frozen-lockfile`, and opens/updates PR `chore/update-mediapipe-<version>`. When empty, runs `pnpm up --latest` on `chore/auto-update-dependencies`. When `merge_release_branch: true` and `origin/release` exists, merges `origin/release` first. Gated by `test:ui`, `build`, and small `spec-validation` tests before pushing with `secrets.MEDIAPIPEBOT`. |

### Critical CI & `zizmor` Rules
Every PR is checked by **GitHub Actions Scan (`zizmor`)** and **Google GitHub Admin**. When editing `.github/workflows/*.yaml`:
1. **Pin every `uses:` action to a 40-character commit SHA** with a trailing `# vX.Y.Z` comment (never bare `@v4`).
2. **Least-privilege permissions**: Keep top-level `permissions: contents: read`; grant `pages: write`, `id-token: write`, `contents: write`, or `pull-requests: write` only on the specific job that needs them.
3. **Checkout credentials**: Set `persist-credentials: false` on every `actions/checkout` step that does not push commits.
4. **No template injection in `run:`**: Never interpolate `${{ inputs.* }}`, `${{ matrix.* }}`, `${{ steps.* }}`, or `${{ github.event.* }}` directly inside `run:` scripts—always bind them via `env:` and reference `"$VAR"` in shell.
5. **Preserve `pnpm` lockfile sync in CI**: Under `CI=true`, `pnpm install` defaults to `--frozen-lockfile`; any workflow step that edits `package.json` must explicitly pass `--no-frozen-lockfile`.

---

## 7. Agent Playbooks (Checklists)

### Playbook A: Adding a New Task / Demo
1. **Task implementation**:
   - Add template `src/templates/<task>.html`, controller `src/tasks/<task>.ts` (`setup<Task>` / `cleanup<Task>`), and worker `src/workers/<task>.worker.ts` (extending `BaseWorker`, or using a shared runtime in `src/components/`).
   - If introducing a new `@mediapipe/tasks-*` package, add it to `package.json`, `copy-wasm.js` (`targets`), and `vite.config.ts` (`optimizeDeps.exclude`).
   - Load models through `openModelStream()` / `fetchModelBytes()` (`src/components/model-cache.ts`), register shared hosted models in `src/components/model-registry.ts`, and lock `#delegate-select` to `CPU` if GPU delegation is unsupported.
   - Emit structured result summaries via `publishTestResult('<task>', () => ({ ... }))` (`src/components/test-hooks.ts`).
2. **Navigation & shell registration** (keep all 5 in sync):
   - `src/main.ts` (`routes`), `src/ui/sidebar.ts`, `src/ui/mobile-nav.ts`, `src/ui/banner.ts` (`TASK_BANNER_LINKS`), `src/ui/cover-page.ts`, and `README.md`.
3. **Tests & shared spec**:
   - Add UI tests in `tests/ui/<task>.spec.ts` (use relative `'#/<domain>/<task>'` navigation; verify initial state, controls, mobile layout, and delegate locking if CPU-only).
   - Add the task driver in `tests/lib/task-drivers.ts` (and model mapping in `toWebModelSelectValue()` if `<select>` values differ from spec `modelId`s).
   - Register `"web": "#/<domain>/<task>"` in `google-ai-edge/mediapipe-samples/.github/scripts/release_validate/spec/<domain>/<task>.json` (and update `self_test.py` counts in that repo).
4. **Verify**:
   - `pnpm run format && pnpm exec tsc --noEmit && pnpm run build`
   - `pnpm exec playwright test tests/ui/<task>.spec.ts tests/ui/e2e.spec.ts tests/ui/mobile.spec.ts`
   - `MEDIAPIPE_SPEC_DIR=../mediapipe-samples/.github/scripts/release_validate pnpm exec playwright test --project=spec-validation --grep "@<task>"`

### Playbook B: Adding a New Model or Option to an Existing Task
1. Add shared hosted models to `src/components/model-registry.ts` (set `supportsGpu: false` and `supportedLanguages` if applicable) and wire the model/option into the task controller, template, and worker.
2. Update `toWebModelSelectValue()` and the task's driver block in `tests/lib/task-drivers.ts` so spec cases can select the model and apply any new options.
3. Pin the model in `google-ai-edge/mediapipe-samples/.github/scripts/release_validate/spec/assets.json` and add it to `spec/<domain>/<task>.json` (mark `"large": true` for large models so PR CI stays fast).
4. Verify with `pnpm exec tsc --noEmit`, `pnpm run build`, the task's `tests/ui/` spec, and `playwright test --project=spec-validation --grep "@<task>"`.

### Playbook C: Modifying an Existing Task or Shared Component
1. **DOM / selector changes**: Check `tests/ui/` and `tests/lib/task-drivers.ts` for selectors (`#status-message`, `#delegate-select`, `.model-select`, `#view-mode-toggle`, `#webcamButton`, `#recordButton`, `#image-upload`, `#audio-upload`, `#test-results`, etc.) before renaming IDs/classes or status text patterns.
2. **Worker message / filename changes**: Keep worker filenames matching `tests/lib/gpu-audit.ts`'s route regex (`src/workers/*.worker.ts` / `assets/*.worker-*.js`) and keep `INIT_DONE` / `*_RESULT` / `SYNTHESIS_DONE` / `AUDIO_CHUNK` / `DELEGATE_FALLBACK` message types intact so GPU audit counters reset and flush properly.
3. **Visual changes on Image Segmenter**: Check `tests/ui/image-segmenter.spec.ts` against `tests/__snapshots__/segmentation-cpu-explicit.png`.
4. **Verify**: Run `pnpm run format`, `pnpm exec tsc --noEmit`, `pnpm run build`, and relevant `tests/ui/` + `spec-validation` tests.

### Playbook D: Updating for a New MediaPipe Tasks Release
1. **Pre-release testing with RC tarballs**: Run `pnpm run validate:release --tarballs-dir <dir>` locally (or dispatch `release-validation.yaml` with `tarballs_gcs_path` and `spec_ref`) to test `@mediapipe/tasks-*.tgz` before npm publish.
2. **Once published to npm**: Dispatch `Daily Dependency Update` (`update-dependencies.yaml`) with `mediapipe_version=<X.Y.Z>` (and `merge_release_branch=true` if an `origin/release` branch exists) — or bump `@mediapipe/tasks-*` in `package.json`, run `pnpm install --no-frozen-lockfile`, and open a PR.
3. **Verify**: Confirm `copy-wasm.js` resolves all 5 packages cleanly (`pnpm run build`), and verify all 3 PR CI jobs (`test-ui`, `test-spec (cpu)`, `test-spec (gpu)`) pass before merging.
