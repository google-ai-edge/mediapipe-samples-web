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

import { test, expect, type Page } from '@playwright/test';

/**
 * The image view draws results on a canvas stretched over the `<img>` box, so
 * the box must be exactly as large as the picture painted in it.
 */
async function measure(page: Page) {
  return page.locator('#test-image').evaluate((img: HTMLImageElement) => {
    const canvas = img.parentElement!.querySelector('canvas')!;
    const imageBox = img.getBoundingClientRect();
    const canvasBox = canvas.getBoundingClientRect();
    return {
      naturalAspect: img.naturalWidth / img.naturalHeight,
      image: { x: imageBox.x, y: imageBox.y, width: imageBox.width, height: imageBox.height },
      canvas: { x: canvasBox.x, y: canvasBox.y, width: canvasBox.width, height: canvasBox.height },
    };
  });
}

async function expectOverlayAligned(page: Page, route: string) {
  const { naturalAspect, image, canvas } = await measure(page);
  expect(image.width, `image is laid out on ${route}`).toBeGreaterThan(50);

  // No letterboxing inside the image box.
  const paintedHeight = image.width / naturalAspect;
  expect(Math.abs(image.height - paintedHeight), `image box height on ${route}`).toBeLessThan(1);

  // The overlay covers the picture and nothing else.
  expect(Math.abs(canvas.x - image.x), `overlay left on ${route}`).toBeLessThan(1);
  expect(Math.abs(canvas.y - image.y), `overlay top on ${route}`).toBeLessThan(1);
  expect(Math.abs(canvas.width - image.width), `overlay width on ${route}`).toBeLessThan(1);
  expect(Math.abs(canvas.height - image.height), `overlay height on ${route}`).toBeLessThan(1);
}

async function waitForImage(page: Page, route: string) {
  await page.goto(`#/vision/${route}`);
  await expect
    .poll(() => page.locator('#test-image').evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth))
    .toBeGreaterThan(0);
}

test.describe('Image view overlay alignment', () => {
  // A desktop window in which the preview area is narrower than it is tall, so
  // the sample image is limited by the available width instead of the height.
  test.use({ viewport: { width: 900, height: 800 } });

  for (const route of ['face_landmarker', 'pose_landmarker', 'object_detector', 'interactive_segmenter']) {
    test(`should keep the overlay on the picture in a narrow window (${route})`, async ({ page }) => {
      await waitForImage(page, route);
      await expectOverlayAligned(page, route);
    });
  }

  test('should follow the aspect ratio of an uploaded picture', async ({ page }) => {
    await waitForImage(page, 'face_landmarker');

    // An 800x200 picture: four times as wide as tall.
    const dataUrl = await page.evaluate(() => {
      const canvas = document.createElement('canvas');
      canvas.width = 800;
      canvas.height = 200;
      const ctx = canvas.getContext('2d')!;
      ctx.fillStyle = '#888';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      return canvas.toDataURL('image/png');
    });
    await page.setInputFiles('#image-upload', {
      name: 'wide.png',
      mimeType: 'image/png',
      buffer: Buffer.from(dataUrl.split(',')[1], 'base64'),
    });
    await expect
      .poll(() => page.locator('#test-image').evaluate((img: HTMLImageElement) => img.naturalWidth))
      .toBe(800);

    await expectOverlayAligned(page, 'face_landmarker (uploaded 800x200)');
  });
});
