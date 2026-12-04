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

test.describe('Interactive Segmenter UI', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('#/vision/interactive_segmenter');
    await page.waitForSelector('#status-message', { state: 'visible', timeout: 30000 });
  });

  test.afterEach(async ({ page }) => {
    await page.evaluate(() => {
      if ((window as any).cleanupActiveTask) {
        (window as any).cleanupActiveTask();
      }
    });
  });

  test('should ignore single point stroke shorter than minimum length', async ({ page }) => {
    await expect(page.locator('#status-message')).toHaveText('Ready', { timeout: 30000 });

    await page.click('button[data-value="image"]');
    await expect(page.locator('#test-image')).toBeVisible();
    await expect(page.locator('#status-message')).toHaveText('Ready', { timeout: 30000 });
    await page.waitForTimeout(500);

    // Single click has zero length (< MIN_STROKE_LENGTH) and must be rejected.
    await page.locator('#output_canvas').click({ position: { x: 150, y: 150 } });
    await page.waitForTimeout(1000);
    await expect(page.locator('#status-message')).toHaveText('Ready', { timeout: 5000 });
  });
});
