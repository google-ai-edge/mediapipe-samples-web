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

/**
 * Publishes the natural aspect ratio of the image view's picture as the
 * `--image-aspect` CSS custom property on the image itself.
 *
 * The value is a plain number (width / height). The stylesheet uses it to
 * give the image a box of exactly that ratio: the overlay canvas and pointer
 * coordinates are measured against the box, so it must not be wider or
 * taller than the pixels the image paints.
 */
export function trackImageAspect(image: HTMLImageElement) {
  const apply = () => {
    if (image.naturalWidth > 0 && image.naturalHeight > 0) {
      image.style.setProperty('--image-aspect', (image.naturalWidth / image.naturalHeight).toFixed(4));
    }
  };

  apply();
  // Fires again whenever an uploaded picture replaces the current one.
  image.addEventListener('load', apply);
}
