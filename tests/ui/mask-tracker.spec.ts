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

test.describe('Mask Tracker Task', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('#/vision/mask_tracker');
    await page.waitForSelector('#sample-video', { state: 'visible', timeout: 30000 });
    await expect(page.locator('#status-message')).toHaveText(/Ready/i, { timeout: 60000 });
  });

  test.afterEach(async ({ page }) => {
    await page.evaluate(() => {
      if ((window as any).cleanupActiveTask) {
        (window as any).cleanupActiveTask();
      }
    });
  });

  test('should render clean layout, above-the-fold Add Object button, no CPU delegate, and placeholder', async ({ page }) => {
    await expect(page.locator('.instructions-banner')).toHaveCount(0);
    await expect(page.locator('#delegate-select')).toHaveCount(0);
    await expect(page.locator('#track-cat-preset-btn')).toBeVisible();
    await expect(page.locator('#new-object-btn')).toBeVisible();
    const addBtnBox = await page.locator('#new-object-btn').boundingBox();
    const viewport = page.viewportSize();
    expect(addBtnBox).not.toBeNull();
    expect(addBtnBox!.y + addBtnBox!.height).toBeLessThan(viewport ? viewport.height : 720);

    await expect(page.locator('#point-positive-btn')).toBeVisible();
    await expect(page.locator('#point-negative-btn')).toBeVisible();
    await expect(page.locator('#point-limit-hint')).toContainText('8 points');
    await expect(page.locator('#video-scrubber')).toBeVisible();
    await expect(page.locator('#object-timeline-tracks')).toBeVisible();

    // Clicking "+ Add Object" displays the dashed placeholder card and updates the budget badge
    await page.click('#new-object-btn');
    await expect(page.locator('#new-object-placeholder')).toBeVisible();
    await expect(page.locator('#new-object-placeholder')).toContainText('Object #1');
    await expect(page.locator('#point-budget-badge')).toContainText('0 / 8 pts');

    // Cancelling the placeholder restores the empty state
    await page.click('#cancel-new-object-btn');
    await expect(page.locator('#new-object-placeholder')).toHaveCount(0);
    await expect(page.locator('#tracked-objects-list')).toContainText('No objects selected yet.');
  });

  test('should run Cat & Yarn preset, show numeric latency, populate timelines, and delete objects on first click', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));

    // Switch to fast S256 model for quick CPU/SwiftShader CI execution
    const modelSelect = page.locator('#model-selector-container select').first();
    await modelSelect.selectOption('EdgeTAM S256 FP16');
    await expect(page.locator('#status-message')).toHaveText(/Ready/i, { timeout: 60000 });

    await page.click('#track-cat-preset-btn');

    // Wait until inference completes and numeric latency is displayed
    await expect(page.locator('#status-message')).toHaveText(/Done in \d+ms/, { timeout: 60000 });
    await expect(page.locator('#inference-time-value')).toHaveText(/\d+\.\d{2} ms/, { timeout: 15000 });

    // Both preset objects should show IoU and prompt budgets
    await expect(page.locator('#tracked-objects-list')).toContainText('Object #1');
    await expect(page.locator('#tracked-objects-list')).toContainText('+3/−1+box (6/8)');
    await expect(page.locator('#tracked-objects-list')).toContainText('Object #2');
    await expect(page.locator('#tracked-objects-list')).toContainText('+1/−1+box (4/8)');

    // Multi-object timeline tracks should show both Obj #1 and Obj #2
    await expect(page.locator('#object-timeline-tracks')).toContainText('Obj #1');
    await expect(page.locator('#object-timeline-tracks')).toContainText('Obj #2');

    // Delete Object #2 mid-playback on FIRST click
    await page.click('[data-remove-id="2"]');
    await expect(page.locator('[data-remove-id="2"]')).toHaveCount(0);
    await page.waitForTimeout(800);
    await expect(page.locator('[data-remove-id="2"]')).toHaveCount(0);
    await expect(page.locator('#object-timeline-tracks')).not.toContainText('Obj #2');

    // Delete Object #1 (last object) on FIRST click
    await page.click('[data-remove-id="1"]');
    await expect(page.locator('[data-remove-id="1"]')).toHaveCount(0);
    await page.waitForTimeout(500);
    await expect(page.locator('#tracked-objects-list')).toContainText('No objects selected yet.');

    expect(pageErrors).toEqual([]);
  });

  test('should support scrubbing to mid-video frame and positive/negative point refinement', async ({ page }) => {
    const modelSelect = page.locator('#model-selector-container select').first();
    await modelSelect.selectOption('EdgeTAM S256 FP16');
    await expect(page.locator('#status-message')).toHaveText(/Ready/i, { timeout: 60000 });

    // Scrub to 3.0s
    await page.locator('#video-scrubber').fill('3');
    await page.locator('#video-scrubber').dispatchEvent('input');
    await expect(page.locator('#video-time-current')).toHaveText('00:03.0');

    // Click on video overlay to add Object #1 (positive point)
    const overlay = page.locator('#video-overlay');
    const box = await overlay.boundingBox();
    expect(box).not.toBeNull();
    await page.mouse.click(box!.x + box!.width * 0.55, box!.y + box!.height * 0.5);

    await expect(page.locator('#tracked-objects-list')).toContainText('+1/−0 (1/8)', { timeout: 30000 });
    await expect(page.locator('[data-refining-badge="true"]')).toContainText('Refining');
    await expect(page.locator('#status-message')).toHaveText(/Done in \d+ms/, { timeout: 60000 });

    // Switch to Negative point and refine Object #1
    await page.click('#point-negative-btn');
    await page.mouse.click(box!.x + box!.width * 0.15, box!.y + box!.height * 0.2);

    await expect(page.locator('#tracked-objects-list')).toContainText('+1/−1 (2/8)', { timeout: 15000 });
    await expect(page.locator('#point-budget-badge')).toContainText('Refining Obj #1: 2 / 8 pts');
  });

  test('should hide Track Cat & Yarn button in Webcam mode and keep webcam overlay interactive', async ({ page }) => {
    await expect(page.locator('#track-cat-preset-btn')).toBeVisible();
    await page.click('button[data-value="webcam"]');
    await expect(page.locator('#track-cat-preset-btn')).toBeHidden();
    const webcamOverlay = page.locator('#webcam-overlay');
    await expect(webcamOverlay).toBeVisible();
    const styles = await webcamOverlay.evaluate((el) => {
      const cs = window.getComputedStyle(el);
      return { pointerEvents: cs.pointerEvents, transform: cs.transform };
    });
    expect(styles.pointerEvents).toBe('auto');
    expect(styles.transform).toBe('none');

    // Verify "Webcam Disabled" placeholder fills wrapper and both placeholder & Enable Webcam button are centered
    const wrapperBox = await page.locator('#webcam-video-wrapper').boundingBox();
    const placeholderBox = await page.locator('#webcam-placeholder').boundingBox();
    const webcamBtnBox = await page.locator('#webcamButton').boundingBox();
    expect(wrapperBox).not.toBeNull();
    expect(placeholderBox).not.toBeNull();
    expect(webcamBtnBox).not.toBeNull();
    expect(Math.abs(placeholderBox!.width - wrapperBox!.width)).toBeLessThan(2);
    expect(Math.abs(placeholderBox!.height - wrapperBox!.height)).toBeLessThan(2);
    const wrapperCenterX = wrapperBox!.x + wrapperBox!.width / 2;
    const btnCenterX = webcamBtnBox!.x + webcamBtnBox!.width / 2;
    expect(Math.abs(btnCenterX - wrapperCenterX)).toBeLessThan(2);

    // Switching back to Sample Video restores Track Cat & Yarn
    await page.click('button[data-value="video"]');
    await expect(page.locator('#track-cat-preset-btn')).toBeVisible();
  });
});
