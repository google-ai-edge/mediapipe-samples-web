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

test.describe('Language Detector UI', () => {
  test.beforeEach(async ({ page }) => {
    await page.route('**/language_detector.tflite', (route) => {
      route.fulfill({ path: path.join(__dirname, '..', 'assets', 'language_detector.tflite') });
    });

    await page.goto('#/text/language_detector');
    await expect(page.locator('#status-message')).toHaveText(/(Ready)|(Model loaded)/, { timeout: 30000 });
  });

  test('should lock delegate selector to CPU-only and support sample language chips', async ({ page }) => {
    const delegateSelect = page.locator('#delegate-select');
    await expect(delegateSelect).toBeDisabled();
    await expect(delegateSelect).toHaveValue('CPU');
    await expect(delegateSelect.locator('option')).toHaveCount(1);

    const frenchBtn = page.locator('button:has-text("French")');
    await frenchBtn.click();

    const resultsContainer = page.locator('#detection-results');
    await expect(resultsContainer).toContainText('fr', { timeout: 5000 });
    await expect(page.locator('#inference-time')).toContainText('Inference Time:');
    await expect(page.locator('#inference-time')).not.toContainText('- ms');
  });
});
