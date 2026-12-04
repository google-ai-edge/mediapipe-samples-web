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

import type { BrowserContext } from '@playwright/test';

export const GPU_AUDIT_LOG_PREFIX = '[__MP_GPU_AUDIT__] ';

export interface GpuStats {
  webglPrograms: number;
  webglMlPrograms: number;
  webglDrawCalls: number;
  webglMlDrawCalls: number;
  webgpuPipelines: number;
  webgpuDispatches: number;
  webgpuSubmits: number;
}

/**
 * Injected into both the page (main-thread tasks like retrieval) and worker
 * bundles (vision, audio, text, decision) to verify whether a GPU-delegate
 * test case actually executes ML work on WebGL2 or WebGPU rather than silently
 * running everything on CPU.
 */
export const GPU_EXECUTION_PROBE_SCRIPT = `;(() => {
  if (globalThis.__mpGpuAuditInstalled) return;
  globalThis.__mpGpuAuditInstalled = true;

  const origLog = typeof console !== 'undefined' && typeof console.log === 'function' ? console.log.bind(console) : null;
  const stats = {
    webglPrograms: 0,
    webglMlPrograms: 0,
    webglDrawCalls: 0,
    webglMlDrawCalls: 0,
    webgpuPipelines: 0,
    webgpuDispatches: 0,
    webgpuSubmits: 0,
  };
  globalThis.__mpGpuAudit = stats;

  const resetInferenceCounters = () => {
    stats.webglDrawCalls = 0;
    stats.webglMlDrawCalls = 0;
    stats.webgpuDispatches = 0;
    stats.webgpuSubmits = 0;
  };
  globalThis.__mpResetGpuInferenceCounters = resetInferenceCounters;

  const emit = (tag) => {
    if (origLog) origLog(${JSON.stringify(GPU_AUDIT_LOG_PREFIX)} + tag + ' ' + JSON.stringify(stats));
  };

  // Distinguish MediaPipe / TFLite / MLDrift WebGL2 ML kernels from simple
  // GLSL 1.00 canvas blits or DrawingUtils mask overlays.
  const isMlWebglShader = (src) =>
    typeof src === 'string' &&
    /#version\\s+300\\s+es/.test(src) &&
    (/layout\\s*\\(\\s*location/.test(src) ||
      /\\bargs_/.test(src) ||
      /\\btexelFetch\\s*\\(/.test(src) ||
      /\\btex2darr\\b/.test(src));

  const shaderIsMl = new WeakMap();
  const programShaders = new WeakMap();
  const programIsMl = new WeakMap();
  const currentProgram = new WeakMap();

  const patchWebGlProto = (proto) => {
    if (!proto) return;
    if (typeof proto.shaderSource === 'function') {
      const orig = proto.shaderSource;
      proto.shaderSource = function (shader, src) {
        if (shader && typeof shader === 'object') {
          shaderIsMl.set(shader, isMlWebglShader(src));
        }
        return orig.apply(this, arguments);
      };
    }
    if (typeof proto.attachShader === 'function') {
      const orig = proto.attachShader;
      proto.attachShader = function (program, shader) {
        if (program && typeof program === 'object' && shader && typeof shader === 'object') {
          let set = programShaders.get(program);
          if (!set) {
            set = new Set();
            programShaders.set(program, set);
          }
          set.add(shader);
        }
        return orig.apply(this, arguments);
      };
    }
    if (typeof proto.linkProgram === 'function') {
      const orig = proto.linkProgram;
      proto.linkProgram = function (program) {
        stats.webglPrograms++;
        const attached = program && typeof program === 'object' ? programShaders.get(program) : null;
        if (attached && Array.from(attached).some((s) => shaderIsMl.get(s))) {
          programIsMl.set(program, true);
          stats.webglMlPrograms++;
        }
        return orig.apply(this, arguments);
      };
    }
    if (typeof proto.useProgram === 'function') {
      const orig = proto.useProgram;
      proto.useProgram = function (program) {
        currentProgram.set(this, program || null);
        return orig.apply(this, arguments);
      };
    }
    for (const fnName of ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced']) {
      if (typeof proto[fnName] === 'function') {
        const orig = proto[fnName];
        proto[fnName] = function () {
          stats.webglDrawCalls++;
          const active = currentProgram.get(this);
          if (active && programIsMl.get(active)) {
            stats.webglMlDrawCalls++;
          }
          return orig.apply(this, arguments);
        };
      }
    }
  };

  if (typeof WebGL2RenderingContext !== 'undefined') patchWebGlProto(WebGL2RenderingContext.prototype);
  if (typeof WebGLRenderingContext !== 'undefined') patchWebGlProto(WebGLRenderingContext.prototype);

  if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype) {
    for (const fnName of ['createComputePipeline', 'createComputePipelineAsync']) {
      if (typeof GPUDevice.prototype[fnName] === 'function') {
        const orig = GPUDevice.prototype[fnName];
        GPUDevice.prototype[fnName] = function () {
          stats.webgpuPipelines++;
          return orig.apply(this, arguments);
        };
      }
    }
  }
  if (typeof GPUComputePassEncoder !== 'undefined' && GPUComputePassEncoder.prototype) {
    for (const fnName of ['dispatchWorkgroups', 'dispatchWorkgroupsIndirect']) {
      if (typeof GPUComputePassEncoder.prototype[fnName] === 'function') {
        const orig = GPUComputePassEncoder.prototype[fnName];
        GPUComputePassEncoder.prototype[fnName] = function () {
          stats.webgpuDispatches++;
          return orig.apply(this, arguments);
        };
      }
    }
  }
  if (typeof GPUQueue !== 'undefined' && GPUQueue.prototype && typeof GPUQueue.prototype.submit === 'function') {
    const orig = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function () {
      stats.webgpuSubmits++;
      return orig.apply(this, arguments);
    };
  }

  // In Dedicated Workers, reset inference counters when INIT_DONE is posted
  // (after any queued inference from a previous model/delegate has finished)
  // and emit snapshots on init/inference completion.
  if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
    if (typeof self.postMessage === 'function') {
      const origPostMessage = self.postMessage.bind(self);
      self.postMessage = function (msg) {
        const type = msg && typeof msg === 'object' ? msg.type : '';
        if (type === 'INIT_DONE') {
          resetInferenceCounters();
          emit(type);
        } else if (
          type === 'DELEGATE_FALLBACK' ||
          type === 'SYNTHESIS_DONE' ||
          type === 'AUDIO_CHUNK' ||
          (typeof type === 'string' && type.endsWith('_RESULT'))
        ) {
          emit(type);
        }
        return origPostMessage.apply(self, arguments);
      };
    }
  }
})();`;

export function emptyGpuStats(): GpuStats {
  return {
    webglPrograms: 0,
    webglMlPrograms: 0,
    webglDrawCalls: 0,
    webglMlDrawCalls: 0,
    webgpuPipelines: 0,
    webgpuDispatches: 0,
    webgpuSubmits: 0,
  };
}

export function parseGpuAuditLog(text: string): GpuStats | null {
  if (typeof text !== 'string' || !text.startsWith(GPU_AUDIT_LOG_PREFIX)) return null;
  const braceIdx = text.indexOf('{', GPU_AUDIT_LOG_PREFIX.length);
  if (braceIdx < 0) return null;
  try {
    return JSON.parse(text.slice(braceIdx)) as GpuStats;
  } catch {
    return null;
  }
}

export function combineGpuStats(a?: Partial<GpuStats> | null, b?: Partial<GpuStats> | null): GpuStats {
  const left = a || emptyGpuStats();
  const right = b || emptyGpuStats();
  return {
    webglPrograms: (left.webglPrograms || 0) + (right.webglPrograms || 0),
    webglMlPrograms: (left.webglMlPrograms || 0) + (right.webglMlPrograms || 0),
    webglDrawCalls: (left.webglDrawCalls || 0) + (right.webglDrawCalls || 0),
    webglMlDrawCalls: (left.webglMlDrawCalls || 0) + (right.webglMlDrawCalls || 0),
    webgpuPipelines: (left.webgpuPipelines || 0) + (right.webgpuPipelines || 0),
    webgpuDispatches: (left.webgpuDispatches || 0) + (right.webgpuDispatches || 0),
    webgpuSubmits: (left.webgpuSubmits || 0) + (right.webgpuSubmits || 0),
  };
}

/**
 * Whether real GPU ML work executed during inference: either WebGL2 ML shader
 * programs issuing draw calls, or WebGPU compute workgroups dispatched and
 * submitted. Non-ML WebGL2 mask/canvas blits (e.g. DrawingUtils on CPU) and
 * unused pipeline probes do not count.
 */
export function hasGpuExecution(stats?: Partial<GpuStats> | null): boolean {
  if (!stats) return false;
  const usedWebGlMl = (stats.webglMlDrawCalls || 0) > 0;
  const usedWebGpu = (stats.webgpuDispatches || 0) > 0 && (stats.webgpuSubmits || 0) > 0;
  return usedWebGlMl || usedWebGpu;
}

export function formatGpuStats(stats?: Partial<GpuStats> | null): string {
  const s = stats || emptyGpuStats();
  return `webglMlPrograms=${s.webglMlPrograms || 0}, webglMlDrawCalls=${s.webglMlDrawCalls || 0}, webgpuPipelines=${s.webgpuPipelines || 0}, webgpuDispatches=${s.webgpuDispatches || 0}, webgpuSubmits=${s.webgpuSubmits || 0}`;
}

/**
 * Formats GPU execution evidence lines matching `policy.GPU_EVIDENCE['web']` in
 * `google-ai-edge/mediapipe-samples`. Returns an empty array when no ML work ran
 * on GPU so CPU cases never report spurious GPU evidence.
 */
export function gpuEvidenceLines(stats?: Partial<GpuStats> | null): string[] {
  if (!stats) return [];
  const lines: string[] = [];
  if ((stats.webglMlDrawCalls || 0) > 0) {
    lines.push(`webglMlDrawCalls=${stats.webglMlDrawCalls} (webglMlPrograms=${stats.webglMlPrograms || 0})`);
  }
  if ((stats.webgpuDispatches || 0) > 0 && (stats.webgpuSubmits || 0) > 0) {
    lines.push(
      `webgpuDispatches=${stats.webgpuDispatches}, webgpuSubmits=${stats.webgpuSubmits} (webgpuPipelines=${stats.webgpuPipelines || 0})`
    );
  }
  return lines;
}

/**
 * Installs the GPU execution probe on both main-thread pages and dedicated
 * worker bundles (built `assets/*.worker-*.js` and dev-server `src/workers/*.worker.ts`).
 */
export async function installGpuAudit(context: BrowserContext): Promise<void> {
  await context.addInitScript(GPU_EXECUTION_PROBE_SCRIPT);
  await context.route(/\/(?:assets\/.*\.worker-[^/]+\.js|src\/workers\/.*\.worker\.ts(?:\?.*)?)$/, async (route) => {
    const response = await route.fetch();
    if (response.status() >= 400) {
      await route.fulfill({ response });
      return;
    }
    const body = await response.text();
    await route.fulfill({
      response,
      body: `${GPU_EXECUTION_PROBE_SCRIPT}\n${body}`,
    });
  });
}
