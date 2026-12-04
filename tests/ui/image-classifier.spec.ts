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

test.describe('Image Classifier UI', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/#/vision/image_classifier');
    await expect(page.locator('#status-message')).toHaveText(/Ready|Done in/, { timeout: 60000 });
  });

  test('should update displayed result row count when max results slider changes', async ({ page }) => {
    await expect(page.locator('#classification-results')).toBeVisible();

    await page.fill('#max-results', '1');
    await page.dispatchEvent('#max-results', 'input');

    await expect(page.locator('#max-results-value')).toHaveText('1');
    await expect(page.locator('.classification-item')).toHaveCount(1);
  });
});
