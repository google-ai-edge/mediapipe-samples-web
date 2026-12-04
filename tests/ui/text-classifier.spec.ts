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

test.describe('Text Classification UI', () => {
  let modelFetches = 0;

  test.beforeEach(async ({ page }) => {
    modelFetches = 0;
    await page.route('**/bert_classifier.tflite', (route) => {
      modelFetches++;
      route.fulfill({ path: path.join(__dirname, '..', 'assets', 'bert_classifier.tflite') });
    });
    await page.route('**/average_word_classifier.tflite', (route) => {
      route.fulfill({ path: path.join(__dirname, '..', 'assets', 'average_word_classifier.tflite') });
    });

    await page.goto('#/text/text_classifier');
  });

  test('should lock delegate to CPU-only and switch models without stale result boxes', async ({ page }) => {
    const delegateSelect = page.locator('#delegate-select');
    await expect(delegateSelect).toBeDisabled();
    await expect(delegateSelect).toHaveValue('CPU');
    await expect(delegateSelect.locator('option')).toHaveCount(1);

    const classifyBtn = page.locator('#classify-btn');
    await expect(classifyBtn).toHaveText('Classify', { timeout: 30000 });
    await expect(classifyBtn).toBeEnabled();

    await page.fill('#text-input', 'I love this product, it is amazing!');
    await classifyBtn.click();

    const resultsContainer = page.locator('#classification-results');
    await expect(resultsContainer.locator('.placeholder-results')).toHaveCount(0);
    await expect(resultsContainer.locator('.classification-item')).toHaveCount(2);
    await expect(resultsContainer).toContainText('positive');

    // Switch to Average Word Classifier and back to BERT without leaving stale boxes
    await page.selectOption('.model-select', 'average_word_classifier');
    await expect(page.locator('.model-select option[value="average_word_classifier"]')).toHaveAttribute(
      'data-state',
      'loaded',
      { timeout: 30000 }
    );
    await expect(resultsContainer.locator('.classification-item .class-name').first()).toHaveText('positive', {
      timeout: 30000,
    });
    await expect(resultsContainer.locator('.classification-item')).toHaveCount(2);

    await page.selectOption('.model-select', 'bert_classifier');
    await expect(page.locator('.model-select option[value="bert_classifier"]')).toHaveAttribute(
      'data-state',
      'loaded',
      { timeout: 30000 }
    );
    await expect(resultsContainer.locator('.classification-item .class-name').first()).toHaveText('positive', {
      timeout: 30000,
    });
    await expect(resultsContainer.locator('.classification-item')).toHaveCount(2);
  });

  test('should cache the downloaded model and reuse it after a reload', async ({ page }) => {
    const classifyBtn = page.locator('#classify-btn');
    await expect(classifyBtn).toHaveText('Classify', { timeout: 30000 });
    expect(modelFetches).toBe(1);

    await expect
      .poll(
        () =>
          page.evaluate(async () => {
            const cache = await caches.open('mediapipe-models-v1');
            return (await cache.keys()).map((req) => req.url);
          }),
        { timeout: 10000 }
      )
      .toContainEqual(expect.stringContaining('bert_classifier.tflite'));

    // Second load is served from the Cache API with no new network fetch.
    await page.reload();
    await expect(classifyBtn).toHaveText('Classify', { timeout: 30000 });
    expect(modelFetches).toBe(1);

    const badge = page.locator('#model-selector-container-model-badge');
    await expect(badge).toBeVisible();
    await expect(badge).toHaveText(/Active/);
    await expect(badge).toHaveAttribute('data-state', 'loaded');
    await expect(page.locator('.model-select option[value="bert_classifier"]')).toHaveAttribute('data-state', 'loaded');
    await expect(page.locator('.model-select option[value="average_word_classifier"]')).not.toHaveAttribute(
      'data-state',
      /.*/
    );
    await expect(page.locator('.model-select option[value="average_word_classifier"]')).toContainText('0.7 MB');
  });
});
