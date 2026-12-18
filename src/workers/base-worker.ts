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

import { openModelStream, trackProgress, type ModelStream } from '../components/model-cache';

const SAFE_JS_MODULE_PATH_RE = /\.m?js(?:[?#]|$)/i;

export abstract class BaseWorker<T> {
  protected taskInstance: T | undefined;
  protected isInitializing = false;
  protected currentOptions: any = {};
  protected basePath = '/';
  protected isProcessing = false;
  private messageQueue: MessageEvent[] = [];

  protected static resolveSameOriginJsPath(basePath: string, fileName: string): string {
    const normalizedBase = basePath.endsWith('/') ? basePath : `${basePath}/`;
    const url = new URL(`${normalizedBase}${fileName}`, self.location.origin);
    if (url.origin !== self.location.origin || !SAFE_JS_MODULE_PATH_RE.test(url.pathname)) {
      throw new Error(`Invalid module path: ${url.href}`);
    }
    return url.href;
  }

  protected static async loadWasmModule(basePath: string, fileName: string): Promise<any> {
    const url = BaseWorker.resolveSameOriginJsPath(basePath, fileName);

    const module = await import(/* @vite-ignore */ url);
    const ModuleFactory = module.default;

    const wasmModule = await ModuleFactory({
      print: (text: string) => console.log('[MediaPipe Debug]:', text),
      printErr: (text: string) => console.error('[MediaPipe Error]:', text),
      custom_dbg: (text: string) => console.log('[MediaPipe Debug]:', text),
    });

    return wasmModule;
  }

  constructor() {
    self.onmessage = (event: MessageEvent) => this.enqueueMessage(event);
  }

  private enqueueMessage(event: MessageEvent): void {
    this.messageQueue.push(event);
    if (this.isProcessing) return;
    void this.drainQueue();
  }

  private async drainQueue(): Promise<void> {
    this.isProcessing = true;
    try {
      while (this.messageQueue.length > 0) {
        const next = this.messageQueue.shift()!;
        await this.handleMessage(next);
      }
    } finally {
      this.isProcessing = false;
    }
  }

  protected async handleMessage(event: MessageEvent): Promise<void> {
    const { type } = event.data;

    try {
      if (type === 'INIT') {
        const { modelAssetPath, delegate, baseUrl, modelName, ...rest } = event.data;
        this.basePath = baseUrl || '/';
        this.currentOptions = { modelAssetPath, delegate, modelName, ...rest };

        await this.initializeBase(event.data);

        const payload = this.getInitPayload();
        // `delegate` is the one actually in use, i.e. CPU after a GPU fallback.
        self.postMessage({ type: 'INIT_DONE', modelName, delegate: this.currentOptions.delegate, ...payload });
      } else if (type === 'SET_OPTIONS') {
        const { type: _type, ...optionsToUpdate } = event.data;
        Object.assign(this.currentOptions, optionsToUpdate);
        await this.updateOptions(optionsToUpdate);
        self.postMessage({ type: 'OPTIONS_UPDATED' });
      } else if (type === 'CLEANUP') {
        if (this.taskInstance) {
          (this.taskInstance as any).close?.();
          this.taskInstance = undefined;
        }
        self.postMessage({ type: 'CLEANUP_DONE' });
      } else {
        await this.handleCustomMessage(event.data);
      }
    } catch (error: any) {
      console.error('Worker Error:', error);
      self.postMessage({ type: 'ERROR', requestType: type, error: error?.message || String(error) });
    }
  }

  private async initializeBase(data: any): Promise<void> {
    if (this.isInitializing) return;
    this.isInitializing = true;

    try {
      if (this.taskInstance) {
        (this.taskInstance as any).close?.();
        this.taskInstance = undefined;
      }
      await this.initializeTask(data);
    } catch (error: any) {
      if (this.currentOptions.delegate === 'GPU') {
        const diagnostics = this.diagnoseWebGLFailure();
        console.warn('Worker GPU delegate initialization failed, falling back to CPU:', error, diagnostics);
        this.currentOptions.delegate = 'CPU';
        self.postMessage({ type: 'DELEGATE_FALLBACK', ...diagnostics });
        if (this.taskInstance) {
          try {
            (this.taskInstance as any).close?.();
          } catch (_) {}
          this.taskInstance = undefined;
        }
        await this.initializeTask(data);
      } else {
        throw error;
      }
    } finally {
      this.isInitializing = false;
    }
  }

  private diagnoseWebGLFailure(): { reason: string; advice: string } {
    let gl2: RenderingContext | null = null;
    let gl1: RenderingContext | null = null;
    try {
      if (typeof OffscreenCanvas === 'undefined') {
        return {
          reason: 'OffscreenCanvas unsupported',
          advice: 'OffscreenCanvas is unsupported in this browser environment.',
        };
      }
      const testCanvas = new OffscreenCanvas(1, 1);
      gl2 = testCanvas.getContext('webgl2');
      if (typeof WebGL2RenderingContext === 'undefined' || !(gl2 instanceof WebGL2RenderingContext)) {
        gl1 = testCanvas.getContext('webgl');
        if (!gl1) {
          return {
            reason: 'WebGL disabled',
            advice: 'WebGL is disabled or unsupported in browser settings.',
          };
        }
        return {
          reason: 'WebGL 2.0 unsupported',
          advice: 'Device supports WebGL 1.0, but MediaPipe GPU requires WebGL 2.0.',
        };
      }

      if (gl2.isContextLost()) {
        return {
          reason: 'WebGL context lost',
          advice:
            'Maximum active WebGL contexts limit exceeded for this domain.' + ' Please close other tabs or refresh.',
        };
      }

      const debugInfo = gl2.getExtension('WEBGL_debug_renderer_info');
      if (debugInfo) {
        const rawParam = gl2.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) ?? '';
        const renderer = String(rawParam).toLowerCase();
        if (renderer.includes('swiftshader') || renderer.includes('software')) {
          return {
            reason: 'Software WebGL renderer',
            advice: 'Hardware acceleration disabled in browser.',
          };
        }
      }
    } catch (_) {
      // Best-effort WebGL capability probe; fall back to generic diagnostics.
    } finally {
      (gl2 as WebGL2RenderingContext | null)?.getExtension('WEBGL_lose_context')?.loseContext();
      (gl1 as WebGLRenderingContext | null)?.getExtension('WEBGL_lose_context')?.loseContext();
    }

    return {
      reason: 'GPU graph initialization failed',
      advice: 'GPU delegate initialization failed in WebAssembly.',
    };
  }

  /**
   * Opens the model selected by the page as a byte stream, reporting download
   * progress to the page. Uploaded files (`modelFile`) are streamed directly;
   * URLs (`modelAssetPath`) go through the shared model cache so a model is only
   * downloaded once and then reused by every task.
   */
  protected async openModelStream(): Promise<ModelStream> {
    const onProgress = (loaded: number, total: number): void => {
      self.postMessage({ type: 'LOAD_PROGRESS', loaded, total });
    };

    const file: File | undefined = this.currentOptions.modelFile;
    if (file) {
      return {
        stream: trackProgress(file.stream(), file.size, onProgress),
        size: file.size,
        fromCache: false,
        cached: Promise.resolve(false),
      };
    }

    const url: string | undefined = this.currentOptions.modelAssetPath;
    if (!url) {
      throw new Error('No model selected');
    }
    const model = await openModelStream(url, onProgress);
    // Let the page refresh its "already downloaded" indicators once the model is on disk.
    model.cached.then((ok) => ok && self.postMessage({ type: 'MODEL_CACHED', url }));
    return model;
  }

  /** Loads the whole model into memory (for tasks that take a `Uint8Array`). */
  protected async loadModelAsset(): Promise<ArrayBuffer> {
    const { stream } = await this.openModelStream();
    return new Response(stream).arrayBuffer();
  }

  protected getWasmPath(): string {
    const formattedBasePath = this.basePath.endsWith('/') ? this.basePath : `${this.basePath}/`;
    return new URL(`${formattedBasePath}wasm`, self.location.origin).href.replace(/\/$/, '');
  }

  /** Resolves the task's Wasm fileset using its package-specific `FilesetResolver`. */
  protected async createFileset<F extends { wasmLoaderPath: string }>(
    resolver: (basePath: string, isModule?: boolean) => Promise<F>
  ): Promise<F> {
    const fileset = await resolver(this.getWasmPath(), true);
    fileset.wasmLoaderPath = `${fileset.wasmLoaderPath}?cb=${Date.now()}`; // Force reload
    return fileset;
  }

  protected updateOptions(_?: any): Promise<void> {
    return Promise.resolve();
  }

  protected abstract initializeTask(data?: any): Promise<void>;
  protected abstract handleCustomMessage(data: any): Promise<void>;

  protected getInitPayload(): any {
    return {};
  }
}
