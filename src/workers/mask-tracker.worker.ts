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

/// <reference types="vite/client" />
import {
  FilesetResolver,
  MaskTracker,
  type WasmFileset,
  type MaskTrackerMaskType,
  type MaskTrackerMaskColor,
} from '@mediapipe/tasks-vision';
import { BaseWorker } from './base-worker';

const DEFAULT_CATEGORY_COLORS: MaskTrackerMaskColor[] = [
  [0.0, 0.5, 0.55, 0.6],
  [1.0, 0.44, 0.26, 0.6],
  [0.26, 0.52, 0.96, 0.6],
  [0.24, 0.82, 0.47, 0.6],
  [0.86, 0.3, 0.82, 0.6],
  [0.95, 0.78, 0.16, 0.6],
];

class MaskTrackerWorker extends BaseWorker<MaskTracker> {
  private supportsStrokesFlag = false;
  private messageQueue: Promise<void> = Promise.resolve();
  private currentSessionId = 0;
  private cachedModelKey: string | null = null;
  private cachedModelBytes: Uint8Array | null = null;
  private cachedWasmSourceUrl: string | null = null;
  private cachedWasmBlobUrl: string | null = null;

  // Override BaseWorker.handleMessage with a strict FIFO promise chain so RESET -> ADD_OBJECT -> TRACK_FRAME
  // can never execute out of order when messages arrive while a previous frame is still running.
  protected override async handleMessage(event: MessageEvent): Promise<void> {
    const data = event.data;
    if (data?.type === 'RESET' && typeof data.sessionId === 'number') {
      this.currentSessionId = data.sessionId;
    }

    this.messageQueue = this.messageQueue.then(async () => {
      if (
        data?.type === 'TRACK_FRAME' &&
        typeof data.sessionId === 'number' &&
        data.sessionId < this.currentSessionId
      ) {
        data.bitmap?.close?.();
        return;
      }
      await super.handleMessage(event);
    });
    await this.messageQueue;
  }

  private async resolveMaskTrackerFileset(): Promise<{ wasmLoaderPath: string; wasmBinaryPath: string }> {
    // Use the official FilesetResolver.forMaskTracker() shipped in @mediapipe/tasks-vision@1.5.0.
    const base = await FilesetResolver.forMaskTracker(this.getWasmPath(), true);
    return {
      wasmLoaderPath: base.wasmLoaderPath,
      wasmBinaryPath: base.wasmBinaryPath,
    };
  }

  private getMaskTrackerFileset(rawLoaderPath: string, wasmBinaryPath: string): WasmFileset {
    // Keep `?cb=` ONLY on the small JS loader (~328 KB) so ES module `import()` re-executes
    // `globalThis.ModuleFactory = ModuleFactory` on model switches or delegate fallbacks in the same worker.
    const sep = rawLoaderPath.includes('?') ? '&' : '?';
    return {
      wasmLoaderPath: `${rawLoaderPath}${sep}cb=${Date.now()}`,
      wasmBinaryPath,
    };
  }

  private async getWasmBinaryBlobUrl(networkUrl: string): Promise<string> {
    if (this.cachedWasmSourceUrl === networkUrl && this.cachedWasmBlobUrl) {
      return this.cachedWasmBlobUrl;
    }
    // Evict any legacy `.wasm` entry previously stored in the persistent model cache,
    // which would otherwise serve a stale WASM binary across SDK upgrades (breaking WebGPU init).
    if (typeof caches !== 'undefined') {
      caches
        .open('mediapipe-models-v1')
        .then((cache) => cache.delete(networkUrl))
        .catch(() => {});
    }
    try {
      const response = await fetch(networkUrl);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const wasmBuffer = await response.arrayBuffer();
      if (this.cachedWasmBlobUrl) {
        URL.revokeObjectURL(this.cachedWasmBlobUrl);
      }
      const blob = new Blob([wasmBuffer], { type: 'application/wasm' });
      this.cachedWasmBlobUrl = URL.createObjectURL(blob);
      this.cachedWasmSourceUrl = networkUrl;
      return this.cachedWasmBlobUrl;
    } catch (err) {
      console.warn('[MaskTracker] Falling back to direct WASM URL:', err);
      return networkUrl;
    }
  }

  private async getModelBytes(): Promise<Uint8Array> {
    const file: File | undefined = this.currentOptions.modelFile;
    const key = file
      ? `file:${file.name}:${file.size}:${file.lastModified}`
      : `url:${this.currentOptions.modelAssetPath || ''}`;

    if (this.cachedModelKey === key && this.cachedModelBytes && this.cachedModelBytes.byteLength > 0) {
      return this.cachedModelBytes;
    }

    const modelBuffer = await this.loadModelAsset();
    const bytes = new Uint8Array(modelBuffer);
    this.cachedModelKey = key;
    this.cachedModelBytes = bytes;
    return bytes;
  }

  protected async initializeTask(): Promise<void> {
    const t0 = performance.now();
    const resolved = await this.resolveMaskTrackerFileset();
    const rawWasmBinaryUrl = resolved.wasmBinaryPath;

    // Download the .task model (persisted in Cache API) and .wasm binary (HTTP-cached, in-memory blob)
    // in parallel so cold loads overlap both transfers without ever pinning stale WASM across SDK updates.
    let wasmDone = false;
    const wasmPromise = this.getWasmBinaryBlobUrl(rawWasmBinaryUrl).then((url) => {
      wasmDone = true;
      return url;
    });
    const modelPromise = this.getModelBytes().then((bytes) => {
      // Transition UI the exact instant model bytes finish, even if WASM is still finishing download.
      self.postMessage({
        type: 'INIT_STAGE',
        status: wasmDone ? 'Initializing Task...' : 'Loading Runtime...',
      });
      return bytes;
    });

    const [modelBytes, wasmBinaryUrl] = await Promise.all([modelPromise, wasmPromise]);
    const fileset = this.getMaskTrackerFileset(resolved.wasmLoaderPath, wasmBinaryUrl);
    const tModel = performance.now();

    // Explicitly transition UI to "Initializing Task..." while WASM compiles & WebGPU pipelines initialize.
    self.postMessage({ type: 'INIT_STAGE', status: 'Initializing Task...' });

    const maskType: MaskTrackerMaskType = this.currentOptions.maskType || 'OBJECT_MASKS';
    const enableRoiTracking: boolean =
      this.currentOptions.enableRoiTracking !== undefined ? this.currentOptions.enableRoiTracking : true;

    this.taskInstance = await MaskTracker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetBuffer: modelBytes,
        delegate: this.currentOptions.delegate || 'GPU',
      },
      maskType,
      maskColors: maskType === 'CATEGORY_MASK' ? DEFAULT_CATEGORY_COLORS : undefined,
      enableRoiTracking,
    });

    const tDone = performance.now();
    console.info(
      `[MaskTracker] Ready — download/cache (model+wasm parallel): ${Math.round(tModel - t0)}ms, init (WASM+WebGPU): ${Math.round(tDone - tModel)}ms`
    );

    try {
      this.supportsStrokesFlag = this.taskInstance.supportsStrokes();
    } catch {
      this.supportsStrokesFlag = false;
    }
  }

  protected override getInitPayload(): any {
    return {
      supportsStrokes: this.supportsStrokesFlag,
      delegate: this.currentOptions.delegate || 'GPU',
    };
  }

  protected async handleCustomMessage(data: any): Promise<void> {
    const { type, sessionId } = data;
    if (!this.taskInstance) {
      if (type === 'TRACK_FRAME' && data.bitmap) {
        data.bitmap.close();
      }
      if (type === 'RESET') {
        self.postMessage({ type: 'TRACKER_RESET', sessionId });
      }
      return;
    }

    if (type === 'ADD_OBJECT') {
      const { objectId, selection } = data;
      this.taskInstance.addObject(objectId, selection);
      self.postMessage({ type: 'OBJECT_UPDATED', action: 'add', objectId, sessionId });
      return;
    }

    if (type === 'UPDATE_OBJECT') {
      const { objectId, selection } = data;
      this.taskInstance.updateObject(objectId, selection);
      self.postMessage({ type: 'OBJECT_UPDATED', action: 'update', objectId, sessionId });
      return;
    }

    if (type === 'ADD_OBJECT_STROKES') {
      const { objectId, strokes } = data;
      this.taskInstance.addObjectFromStrokes(objectId, strokes);
      self.postMessage({ type: 'OBJECT_UPDATED', action: 'add_strokes', objectId, sessionId });
      return;
    }

    if (type === 'UPDATE_OBJECT_STROKES') {
      const { objectId, strokes } = data;
      this.taskInstance.updateObjectFromStrokes(objectId, strokes);
      self.postMessage({ type: 'OBJECT_UPDATED', action: 'update_strokes', objectId, sessionId });
      return;
    }

    if (type === 'REMOVE_OBJECT') {
      const { objectId } = data;
      this.taskInstance.removeObject(objectId);
      self.postMessage({ type: 'OBJECT_UPDATED', action: 'remove', objectId, sessionId });
      return;
    }

    if (type === 'RESET') {
      this.taskInstance.reset();
      self.postMessage({ type: 'TRACKER_RESET', sessionId });
      return;
    }

    if (type === 'TRACK_FRAME') {
      const { bitmap, timestampMs, frameSeq } = data;
      try {
        if (typeof sessionId === 'number' && sessionId < this.currentSessionId) {
          return;
        }
        const startTimeMs = performance.now();
        const result = await this.taskInstance.trackForVideo(bitmap, timestampMs);
        const inferenceTime = performance.now() - startTimeMs;

        const transferables: Transferable[] = [];
        const objects = result.objects.map((obj) => {
          let maskBuffer: ArrayBuffer | undefined;
          let maskWidth = 0;
          let maskHeight = 0;
          if (obj.mask) {
            maskWidth = obj.mask.width;
            maskHeight = obj.mask.height;
            maskBuffer = obj.mask.data.buffer;
            transferables.push(maskBuffer);
          }
          return {
            id: obj.id,
            score: obj.score,
            iouPrediction: obj.iouPrediction,
            boundingBox: obj.boundingBox,
            maskBuffer,
            maskWidth,
            maskHeight,
          };
        });

        let categoryMaskBuffer: ArrayBuffer | undefined;
        let categoryMaskWidth = 0;
        let categoryMaskHeight = 0;
        if (result.categoryMask) {
          categoryMaskWidth = result.categoryMask.width;
          categoryMaskHeight = result.categoryMask.height;
          categoryMaskBuffer = result.categoryMask.data.buffer;
          transferables.push(categoryMaskBuffer);
        }

        (self as any).postMessage(
          {
            type: 'TRACK_RESULT',
            sessionId,
            frameSeq,
            timestampMs: result.timestampMs,
            inferenceTime,
            objects,
            categoryMaskBuffer,
            categoryMaskWidth,
            categoryMaskHeight,
          },
          transferables
        );
      } finally {
        bitmap.close();
      }
    }
  }
}

new MaskTrackerWorker();
