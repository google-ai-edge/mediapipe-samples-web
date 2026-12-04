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

import { test, expect } from '@playwright/test';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

test.describe('Image Segmentation UI', () => {
  let imagePath: string;

  test.beforeAll(() => {
    imagePath = path.resolve(__dirname, '..', '..', 'public', 'dog.jpg');
  });

  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => window.localStorage.clear());

    await page.route('**/deeplab_v3.tflite', (route) => {
      route.fulfill({ path: path.join(__dirname, '..', 'assets', 'deeplab_v3.tflite') });
    });
    await page.route('**/hair_segmenter.tflite', (route) => {
      route.fulfill({ path: path.join(__dirname, '..', 'assets', 'hair_segmenter.tflite') });
    });

    await page.goto('?delegate=CPU#/vision/image_segmenter');
    await page.waitForSelector('h2:has-text("Image Segmentation")');
    await page.waitForSelector('#view-mode-toggle button[data-value="image"]');
    await expect(page.locator('#status-message')).toHaveText(/(Model loaded\. Ready\.)|(Done)|(Ready)/, {
      timeout: 120000,
    });
    await expect(page.locator('#webcamButton')).toBeEnabled({ timeout: 120000 });
  });

  test.afterEach(async ({ page }) => {
    await page.evaluate(() => {
      if ((window as any).cleanupActiveTask) {
        (window as any).cleanupActiveTask();
      }
    });
  });

  test('should update output type and opacity controls', async ({ page }) => {
    await expect(page.locator('.model-select')).toHaveValue('deeplab_v3');
    await page.selectOption('#delegate-select', 'CPU');
    await expect(page.locator('#output-type')).toHaveValue('CATEGORY_MASK');

    await page.setInputFiles('#image-upload', imagePath);
    await expect(page.locator('#status-message')).toHaveText(/(Done)|(Ready)|(Model loaded)/, { timeout: 15000 });
    await expect(page.locator('#inference-time')).not.toContainText('- ms');

    // Switch to Confidence Masks & verify class selector appears
    await page.selectOption('#output-type', 'CONFIDENCE_MASKS');
    await expect(page.locator('#class-select-container')).toBeVisible();
    await expect(page.locator('#status-message')).toHaveText(/(Done)|(Ready)|(Model loaded)/, { timeout: 15000 });

    // Adjust opacity slider
    await page.fill('#opacity', '0.2');
    await page.locator('#opacity').dispatchEvent('input');
    await expect(page.locator('#image-canvas')).toHaveCSS('opacity', '0.2');
    await expect(page.locator('#test-results')).toBeAttached();
  });

  test('should match golden visual screenshot on CPU', async ({ page }) => {
    await page.selectOption('#delegate-select', 'CPU');
    await page.setInputFiles('#image-upload', imagePath);

    await expect(page.locator('#status-message')).toHaveText(/(Done)|(Ready)|(Model loaded)/, { timeout: 15000 });
    await expect(page.locator('#inference-time')).not.toContainText('- ms');
    await expect(page.locator('#test-results')).toBeAttached();

    await expect(page).toHaveScreenshot('segmentation-cpu-explicit.png', { maxDiffPixelRatio: 0.2, timeout: 10000 });
  });

  test('should support webcam toggling', async ({ page }) => {
    await page.click('#view-mode-toggle button[data-value="video"]');
    await page.waitForSelector('#webcamButton:not([disabled])');

    await page.click('#webcamButton');
    await expect(page.locator('#webcamButton')).not.toHaveText('Initializing...', { timeout: 15000 });
    await expect(page.locator('#inference-time')).not.toHaveText('Inference Time: - ms', { timeout: 30000 });

    await page.click('#webcamButton');
    await expect(page.locator('#webcamButton')).toHaveText('Enable Webcam', { timeout: 10000 });
  });

  test('should handle custom model uploads', async ({ page }) => {
    const modelPath = path.resolve(__dirname, '..', 'assets', 'deeplab_v3.tflite');

    await page.click('#model-selector-container-toggle button[data-value="upload"]');
    await page.setInputFiles('.model-upload', modelPath);

    await expect(page.locator('#status-message')).toHaveText(/(Model loaded\. Ready\.)|(Ready)|(Done)/, {
      timeout: 60000,
    });

    await page.setInputFiles('#image-upload', imagePath);
    await expect(page.locator('#status-message')).toHaveText(/(Done)|(Ready)|(Model loaded)/, { timeout: 15000 });
    await expect(page.locator('#test-results')).toBeAttached();
  });
});
