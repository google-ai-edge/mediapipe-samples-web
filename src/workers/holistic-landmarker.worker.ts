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

import { HolisticLandmarker, HolisticLandmarkerResult, FilesetResolver } from '@mediapipe/tasks-vision';
import { BaseWorker } from './base-worker';
import { summarizeFloatMask } from './mask-stats';

function serializeHolisticResult(result: HolisticLandmarkerResult) {
  let maskStats = null;
  if (result.poseSegmentationMasks && result.poseSegmentationMasks.length > 0) {
    const firstMask = result.poseSegmentationMasks[0];
    if (firstMask) {
      maskStats = summarizeFloatMask(firstMask.getAsFloat32Array(), firstMask.width, firstMask.height);
    }
    for (const m of result.poseSegmentationMasks) {
      try {
        m.close();
      } catch (_) {}
    }
  }
  return {
    faceLandmarks: result.faceLandmarks,
    faceBlendshapes: result.faceBlendshapes,
    poseLandmarks: result.poseLandmarks,
    poseWorldLandmarks: result.poseWorldLandmarks,
    leftHandLandmarks: result.leftHandLandmarks,
    leftHandWorldLandmarks: result.leftHandWorldLandmarks,
    rightHandLandmarks: result.rightHandLandmarks,
    rightHandWorldLandmarks: result.rightHandWorldLandmarks,
    maskStats,
  };
}

function prepareHolisticBitmap(bitmap: ImageBitmap): { input: ImageBitmap | OffscreenCanvas; ownsInput: boolean } {
  // HolisticLandmarker runs pose, face, both hands, and segmentation in a single
  // WASM graph. Very large inputs can exceed CPU WASM memory and degrade single-frame
  // hand-ROI accuracy; match the reference sample by capping height to 480px (width aligned to 16).
  const maxHeight = 480;
  if (bitmap.height <= maxHeight) {
    return { input: bitmap, ownsInput: false };
  }
  const scaledW = Math.max(16, Math.round((bitmap.width * (maxHeight / bitmap.height)) / 16) * 16);
  const canvas = new OffscreenCanvas(scaledW, maxHeight);
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return { input: bitmap, ownsInput: false };
  }
  ctx.drawImage(bitmap, 0, 0, scaledW, maxHeight);
  return { input: canvas, ownsInput: true };
}

class HolisticLandmarkerWorker extends BaseWorker<HolisticLandmarker> {
  private activeRunningMode: 'IMAGE' | 'VIDEO' = 'IMAGE';

  private buildOptions(runningMode: 'IMAGE' | 'VIDEO') {
    return {
      runningMode,
      outputFaceBlendshapes: Boolean(this.currentOptions.outputFaceBlendshapes),
      outputPoseSegmentationMasks: Boolean(this.currentOptions.outputPoseSegmentationMasks),
    };
  }

  protected async initializeTask(data: any): Promise<void> {
    const vision = await this.createFileset((basePath, isModule) => FilesetResolver.forVisionTasks(basePath, isModule));
    const modelBuffer = await this.loadModelAsset();
    const mode: 'IMAGE' | 'VIDEO' = data?.runningMode === 'VIDEO' ? 'VIDEO' : 'IMAGE';
    this.activeRunningMode = mode;

    this.taskInstance = await HolisticLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetBuffer: new Uint8Array(modelBuffer),
        delegate: this.currentOptions.delegate || 'GPU',
      },
      ...this.buildOptions(mode),
    });
  }

  protected async updateOptions(data: any): Promise<void> {
    if (!this.taskInstance) return;
    const mode: 'IMAGE' | 'VIDEO' =
      (data?.runningMode || this.currentOptions.runningMode) === 'VIDEO' ? 'VIDEO' : 'IMAGE';
    // Avoid redundant setOptions calls (which rebuild the C++ graph and can hit WASM OOM on CPU).
    if (mode === this.activeRunningMode) return;
    this.activeRunningMode = mode;
    await this.taskInstance.setOptions(this.buildOptions(mode));
  }

  protected async handleCustomMessage(data: any): Promise<void> {
    const { type, ...rest } = data;

    if (type === 'DETECT_IMAGE' && this.taskInstance) {
      const startTimeMs = performance.now();
      const { input } = prepareHolisticBitmap(rest.bitmap);
      const result = this.taskInstance.detect(input as any);
      rest.bitmap?.close?.();
      self.postMessage({
        type: 'DETECT_RESULT',
        result: serializeHolisticResult(result),
        mode: 'IMAGE',
        inferenceTime: performance.now() - startTimeMs,
      });
    } else if (type === 'DETECT_VIDEO' && this.taskInstance) {
      try {
        const startTimeMs = performance.now();
        const { input } = prepareHolisticBitmap(rest.bitmap);
        const result = this.taskInstance.detectForVideo(input as any, rest.timestampMs);
        rest.bitmap?.close?.();
        self.postMessage({
          type: 'DETECT_RESULT',
          result: serializeHolisticResult(result),
          mode: 'VIDEO',
          inferenceTime: performance.now() - startTimeMs,
        });
      } catch (e: any) {
        rest.bitmap?.close?.();
        console.error('Video detection error:', e);
        self.postMessage({ type: 'ERROR', error: e?.message || String(e) });
      }
    } else if (type === 'CLEANUP') {
      this.taskInstance?.close();
      this.taskInstance = undefined;
    }
  }
}

new HolisticLandmarkerWorker();
