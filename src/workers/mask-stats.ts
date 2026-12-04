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

export interface FloatMaskSummary {
  width: number;
  height: number;
  channels: number;
  min: number | null;
  max: number | null;
  nonFinite: number;
  fraction: number;
  centroid: { x: number; y: number } | null;
  bounds: { minX: number; maxX: number; minY: number; maxY: number } | null;
  probes?: Record<string, boolean>;
}

/**
 * Summarizes a single-channel `[0, 1]` float confidence mask into the plain
 * JSON shape expected by the shared release validation verifiers (`verify.py`).
 */
export function summarizeFloatMask(
  values: Float32Array,
  width: number,
  height: number,
  probes?: Record<string, [number, number]>,
  threshold = 0.5
): FloatMaskSummary {
  let min = Infinity;
  let max = -Infinity;
  let nonFinite = 0;
  let above = 0;
  let sumX = 0;
  let sumY = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      nonFinite++;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    if (v > threshold) {
      const x = i % width;
      const y = (i - x) / width;
      above++;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  const finite = values.length - nonFinite;
  const summary: FloatMaskSummary = {
    width,
    height,
    channels: 1,
    min: finite > 0 ? min : null,
    max: finite > 0 ? max : null,
    nonFinite,
    fraction: values.length > 0 ? above / values.length : 0,
    centroid: above > 0 && width > 0 && height > 0 ? { x: sumX / above / width, y: sumY / above / height } : null,
    bounds:
      above > 0 && width > 0 && height > 0
        ? { minX: minX / width, maxX: (maxX + 1) / width, minY: minY / height, maxY: (maxY + 1) / height }
        : null,
  };

  if (probes && width > 0 && height > 0) {
    const probeResults: Record<string, boolean> = {};
    for (const [name, coords] of Object.entries(probes)) {
      const px = Math.min(width - 1, Math.max(0, Math.round(coords[0] * (width - 1))));
      const py = Math.min(height - 1, Math.max(0, Math.round(coords[1] * (height - 1))));
      probeResults[name] = values[py * width + px] > threshold;
    }
    summary.probes = probeResults;
  }

  return summary;
}
