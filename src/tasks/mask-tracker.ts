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

import { BaseTask, type BaseTaskOptions } from '../components/base-task';
import { getKnownModelSize } from '../components/model-cache';
import { ViewToggle } from '../components/view-toggle';
import type { ModelSelectorConfig } from '../components/model-selector';
import type {
  NormalizedKeypoint as Point,
  RectF as NormalizedRect,
  MaskTrackerMaskType,
} from '@mediapipe/tasks-vision';

// @ts-ignore
import template from '../templates/mask-tracker.html?raw';

interface TrackedObjectRenderData {
  id: number;
  score: number;
  iouPrediction: number;
  boundingBox: NormalizedRect;
  maskBuffer?: ArrayBuffer;
  maskWidth: number;
  maskHeight: number;
}

interface TrackResultPayload {
  sessionId?: number;
  frameSeq: number;
  videoTimeSec?: number;
  timestampMs: number;
  inferenceTime: number;
  objects: TrackedObjectRenderData[];
  categoryMaskBuffer?: ArrayBuffer;
  categoryMaskWidth: number;
  categoryMaskHeight: number;
}

interface ObjectPromptState {
  positivePoints: Point[];
  negativePoints: Point[];
  box?: NormalizedRect;
  frameTime: number;
}

interface TimelineSegment {
  start: number;
  end: number;
  visible: boolean;
}

interface ObjectTimelineData {
  promptTimes: number[];
  segments: TimelineSegment[];
}

const MAX_POINTS_PER_OBJECT = 8;
const BOX_POINT_COST = 2;

const OBJECT_COLORS_RGB: [number, number, number][] = [
  [0, 127, 139], // MediaPipe Teal
  [255, 112, 67], // Coral Orange
  [66, 132, 245], // Dodger Blue
  [60, 210, 120], // Emerald Green
  [220, 75, 210], // Magenta
  [240, 200, 40], // Amber
];

function formatTimeMMSS(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${String(mins).padStart(2, '0')}:${secs < 10 ? '0' : ''}${secs.toFixed(1)}`;
}

class MaskTrackerTask extends BaseTask {
  private sourceMode: 'video' | 'webcam' = 'video';
  private promptMode: 'point' | 'box' | 'stroke' = 'point';
  private pointPolarity: 'positive' | 'negative' = 'positive';
  private maskType: MaskTrackerMaskType = 'OBJECT_MASKS';
  private enableRoiTracking = true;

  private sampleVideo!: HTMLVideoElement;
  private videoOverlay!: HTMLCanvasElement;
  private videoOverlayCtx!: CanvasRenderingContext2D;
  private webcamVideo!: HTMLVideoElement;
  private webcamOverlay!: HTMLCanvasElement;
  private webcamOverlayCtx!: CanvasRenderingContext2D;

  private playPauseBtn!: HTMLButtonElement;
  private restartVideoBtn!: HTMLButtonElement;
  private uploadVideoBtn!: HTMLButtonElement;
  private videoUploadInput!: HTMLInputElement;
  private webcamButton!: HTMLButtonElement;
  private webcamPlaceholder!: HTMLElement;
  private trackedObjectsListEl!: HTMLElement;
  private pointPolarityGroup!: HTMLElement;
  private pointPositiveBtn!: HTMLButtonElement;
  private pointNegativeBtn!: HTMLButtonElement;
  private pointBudgetBadge!: HTMLElement;
  private newObjectBtn!: HTMLButtonElement;
  private presetBtn!: HTMLButtonElement;

  // Timeline & scrubber elements
  private videoScrubber!: HTMLInputElement;
  private videoTimeCurrentEl!: HTMLElement;
  private videoTimeDurationEl!: HTMLElement;
  private objectTimelineTracksEl!: HTMLElement;

  private maskScratchCanvas: HTMLCanvasElement;
  private maskScratchCtx: CanvasRenderingContext2D;

  private sessionId = 0;
  private nextObjectId = 1;
  private activeObjectIds = new Set<number>();
  private selectedObjectId: number | null = null;
  private pendingNewObjectPlaceholder = false;
  private objectPrompts = new Map<number, ObjectPromptState>();
  private objectTimelines = new Map<number, ObjectTimelineData>();

  private lastResult: TrackResultPayload | null = null;
  private lastResultVideoTime = -1;
  private lastDisplayedFrameBitmap: ImageBitmap | null = null;
  private lastTimestampMs = -1;
  private lastVideoTime = -1;
  private frameSeq = 0;
  private frameSeqVideoTime = new Map<number, number>();
  private pendingFrameBitmaps = new Map<number, ImageBitmap>();
  private isFrameInFlight = false;
  private pendingRetrackAfterInFlight = false;
  private lastTrackedListStructureKey = '';
  private isScrubbing = false;
  private rafId: number | undefined;
  private uploadedVideoUrl: string | null = null;
  private isPresetMode = false;
  private replayTimerId: number | undefined;
  private hasEnteredInitStage = false;

  private pendingResetResolvers = new Map<number, () => void>();
  private pendingFrameResolvers = new Map<string, () => void>();

  // Interactive drawing state
  private isPointerDown = false;
  private dragStart: Point | null = null;
  private dragCurrent: Point | null = null;
  private strokePoints: Point[] = [];

  constructor(options: BaseTaskOptions) {
    super(options);
    this.maskScratchCanvas = document.createElement('canvas');
    this.maskScratchCtx = this.maskScratchCanvas.getContext('2d')!;
  }

  protected override getModelSelectorConfig(): ModelSelectorConfig {
    return {
      accept: '.task,.xpak',
      uploadLabel: 'Choose .task / .xpak File',
      resolveUrl: (value) => this.resolveModelUrl(value),
    };
  }

  protected override getWorkerInitParams(): Record<string, any> {
    return {
      maskType: this.maskType,
      enableRoiTracking: this.enableRoiTracking,
    };
  }

  private getPointUsage(prompt: ObjectPromptState | undefined): number {
    if (!prompt) return 0;
    return prompt.positivePoints.length + prompt.negativePoints.length + (prompt.box ? BOX_POINT_COST : 0);
  }

  private cancelPendingAutoReplay(): void {
    if (this.replayTimerId !== undefined) {
      window.clearTimeout(this.replayTimerId);
      this.replayTimerId = undefined;
    }
  }

  protected override onInitializeUI(): void {
    this.sampleVideo = document.getElementById('sample-video') as HTMLVideoElement;
    this.videoOverlay = document.getElementById('video-overlay') as HTMLCanvasElement;
    this.videoOverlayCtx = this.videoOverlay.getContext('2d')!;
    this.webcamVideo = document.getElementById('webcam') as HTMLVideoElement;
    this.webcamOverlay = document.getElementById('webcam-overlay') as HTMLCanvasElement;
    this.webcamOverlayCtx = this.webcamOverlay.getContext('2d')!;

    this.playPauseBtn = document.getElementById('play-pause-btn') as HTMLButtonElement;
    this.restartVideoBtn = document.getElementById('restart-video-btn') as HTMLButtonElement;
    this.uploadVideoBtn = document.getElementById('upload-video-btn') as HTMLButtonElement;
    this.videoUploadInput = document.getElementById('video-upload-input') as HTMLInputElement;
    this.webcamButton = document.getElementById('webcamButton') as HTMLButtonElement;
    this.webcamPlaceholder = document.getElementById('webcam-placeholder') as HTMLElement;
    this.trackedObjectsListEl = document.getElementById('tracked-objects-list') as HTMLElement;
    this.pointPolarityGroup = document.getElementById('point-polarity-group') as HTMLElement;
    this.pointPositiveBtn = document.getElementById('point-positive-btn') as HTMLButtonElement;
    this.pointNegativeBtn = document.getElementById('point-negative-btn') as HTMLButtonElement;
    this.pointBudgetBadge = document.getElementById('point-budget-badge') as HTMLElement;
    this.newObjectBtn = document.getElementById('new-object-btn') as HTMLButtonElement;

    this.videoScrubber = document.getElementById('video-scrubber') as HTMLInputElement;
    this.videoTimeCurrentEl = document.getElementById('video-time-current') as HTMLElement;
    this.videoTimeDurationEl = document.getElementById('video-time-duration') as HTMLElement;
    this.objectTimelineTracksEl = document.getElementById('object-timeline-tracks') as HTMLElement;

    const promptModeSelect = document.getElementById('prompt-mode-select') as HTMLSelectElement;
    const maskTypeSelect = document.getElementById('mask-type-select') as HTMLSelectElement;
    const roiToggle = document.getElementById('roi-tracking-toggle') as HTMLInputElement;
    this.presetBtn = document.getElementById('track-cat-preset-btn') as HTMLButtonElement;
    const resetBtn = document.getElementById('reset-tracker-btn') as HTMLButtonElement;

    // Resolve sample cat.mp4 against app base path (works on root, subpath, and GitHub Pages)
    // @ts-ignore
    const baseUrl = import.meta.env.BASE_URL || '/';
    this.sampleVideo.src = new URL('cat.mp4', new URL(baseUrl, window.location.origin)).href;

    new ViewToggle(
      'view-mode-toggle',
      [
        { label: 'Sample Video', value: 'video' },
        { label: 'Webcam', value: 'webcam' },
      ],
      'video',
      (value) => this.switchSourceMode(value as 'video' | 'webcam')
    );

    promptModeSelect?.addEventListener('change', () => {
      this.promptMode = promptModeSelect.value as 'point' | 'box' | 'stroke';
      if (this.pointPolarityGroup) {
        this.pointPolarityGroup.style.display = this.promptMode === 'point' ? 'block' : 'none';
      }
      this.lastTrackedListStructureKey = '';
      this.renderTrackedObjectsList();
    });

    this.pointPositiveBtn?.addEventListener('click', () => this.setPointPolarity('positive'));
    this.pointNegativeBtn?.addEventListener('click', () => this.setPointPolarity('negative'));

    this.newObjectBtn?.addEventListener('click', () => {
      this.cancelPendingAutoReplay();
      this.selectedObjectId = null;
      this.pendingNewObjectPlaceholder = true;
      this.setPointPolarity('positive');
      this.updatePointBudgetUI();
      this.renderTrackedObjectsList();
      this.renderObjectTimelineTracks();
    });

    maskTypeSelect?.addEventListener('change', async () => {
      this.maskType = maskTypeSelect.value as MaskTrackerMaskType;
      this.clearLocalTrackingState();
      await this.initializeTask();
    });

    roiToggle?.addEventListener('change', async () => {
      this.enableRoiTracking = roiToggle.checked;
      this.clearLocalTrackingState();
      await this.initializeTask();
    });

    this.presetBtn?.addEventListener('click', () => {
      void this.runCatAndYarnPreset();
    });

    resetBtn?.addEventListener('click', () => {
      void this.resetTrackerAsync();
    });

    // Video playback controls
    this.playPauseBtn?.addEventListener('click', () => {
      this.cancelPendingAutoReplay();
      this.toggleSampleVideoPlayback();
    });
    this.restartVideoBtn?.addEventListener('click', () => {
      this.cancelPendingAutoReplay();
      this.restartSampleVideo();
    });
    this.uploadVideoBtn?.addEventListener('click', () => this.videoUploadInput.click());
    this.videoUploadInput?.addEventListener('change', () => this.handleVideoUpload());

    // Scrubber events: allow user to seek to ANY frame to select/refine objects
    this.videoScrubber?.addEventListener('pointerdown', () => {
      this.isScrubbing = true;
      this.isPresetMode = false;
      this.cancelPendingAutoReplay();
      if (!this.sampleVideo.paused) {
        this.sampleVideo.pause();
      }
    });

    this.videoScrubber?.addEventListener('input', () => {
      this.isPresetMode = false;
      this.cancelPendingAutoReplay();
      if (!this.sampleVideo.paused) {
        this.sampleVideo.pause();
      }
      const targetTime = parseFloat(this.videoScrubber.value);
      if (Number.isFinite(targetTime)) {
        this.sampleVideo.currentTime = targetTime;
        this.syncTimelineReadout(targetTime);
        // Hide stale overlay from a different timestamp while scrubbing
        if (Math.abs(targetTime - this.lastResultVideoTime) > 0.15) {
          this.clearOverlay();
        }
      }
    });

    const finishScrub = () => {
      this.isScrubbing = false;
    };
    this.videoScrubber?.addEventListener('pointerup', finishScrub);
    this.videoScrubber?.addEventListener('change', finishScrub);

    this.sampleVideo.addEventListener('loadedmetadata', () => {
      this.syncOverlayDimensions(this.sampleVideo, this.videoOverlay);
      const duration = this.getVideoDuration();
      if (this.videoScrubber) {
        this.videoScrubber.max = String(duration);
        this.videoScrubber.value = '0';
      }
      if (this.videoTimeDurationEl) {
        this.videoTimeDurationEl.textContent = formatTimeMMSS(duration);
      }
      this.syncTimelineReadout(0);
      this.sampleVideo.currentTime = 0;
    });

    this.sampleVideo.addEventListener('timeupdate', () => {
      if (!this.isScrubbing) {
        this.syncTimelineReadout(this.sampleVideo.currentTime);
      }
    });

    this.sampleVideo.addEventListener('seeked', () => {
      this.syncTimelineReadout(this.sampleVideo.currentTime);
      if (Math.abs(this.sampleVideo.currentTime - this.lastResultVideoTime) > 0.15) {
        this.clearOverlay();
      } else {
        this.renderCurrentOverlay();
      }
    });

    this.sampleVideo.addEventListener('play', () => {
      this.cancelPendingAutoReplay();
      this.updatePlayPauseButton();
      this.startFrameLoop();
    });

    this.sampleVideo.addEventListener('pause', () => {
      this.updatePlayPauseButton();
      this.renderCurrentOverlay();
    });

    this.sampleVideo.addEventListener('ended', () => {
      this.updatePlayPauseButton();
      this.syncTimelineReadout(this.getVideoDuration());
      if (this.activeObjectIds.size > 0 && !this.isFrameInFlight) {
        this.dispatchCurrentFrame(this.sampleVideo);
      }
      if (this.isPresetMode) {
        this.cancelPendingAutoReplay();
        this.replayTimerId = window.setTimeout(() => {
          this.replayTimerId = undefined;
          if (this.isPresetMode && this.sourceMode === 'video' && this.sampleVideo.ended) {
            void this.runCatAndYarnPreset();
          }
        }, 700);
      }
    });

    this.webcamButton?.addEventListener('click', () => this.toggleWebcam());

    this.attachPointerHandlers(this.videoOverlay, false);
    this.attachPointerHandlers(this.webcamOverlay, true);

    this.setPointPolarity('positive');
    this.updatePointBudgetUI();
    this.renderObjectTimelineTracks();
  }

  private getVideoDuration(): number {
    const d = this.sampleVideo?.duration;
    return Number.isFinite(d) && d > 0 ? d : 8;
  }

  private syncTimelineReadout(currentSec: number): void {
    const duration = this.getVideoDuration();
    const clamped = Math.max(0, Math.min(duration, currentSec));
    if (this.videoScrubber && !this.isScrubbing) {
      this.videoScrubber.value = String(clamped);
    }
    if (this.videoTimeCurrentEl) {
      this.videoTimeCurrentEl.textContent = formatTimeMMSS(clamped);
    }
    // Update playhead lines on every object timeline lane without rebuilding DOM on every tick
    const pct = duration > 0 ? (clamped / duration) * 100 : 0;
    const playheads = this.objectTimelineTracksEl?.querySelectorAll<HTMLElement>('.vt-timeline-playhead');
    playheads?.forEach((el) => {
      el.style.left = `${pct}%`;
    });
  }

  private seekToTime(targetSec: number): void {
    this.isPresetMode = false;
    this.cancelPendingAutoReplay();
    this.sampleVideo.pause();
    const clamped = Math.max(0, Math.min(this.getVideoDuration(), targetSec));
    this.sampleVideo.currentTime = clamped;
    this.syncTimelineReadout(clamped);
    if (Math.abs(clamped - this.lastResultVideoTime) > 0.15) {
      this.clearOverlay();
    }
  }

  private recordTimelineObservation(videoTimeSec: number, objects: TrackedObjectRenderData[]): void {
    const duration = this.getVideoDuration();
    const t = Math.max(0, Math.min(duration, videoTimeSec));
    const minSpan = Math.max(0.05, duration / 160);

    for (const obj of objects) {
      let data = this.objectTimelines.get(obj.id);
      if (!data) {
        data = { promptTimes: [], segments: [] };
        this.objectTimelines.set(obj.id, data);
      }
      const bb = obj.boundingBox;
      const hasBox = bb.right - bb.left > 0.005 && bb.bottom - bb.top > 0.005;
      const visible = hasBox && obj.score > -1.0;

      const segs = data.segments;
      const last = segs[segs.length - 1];
      if (last && last.visible === visible && t >= last.start - 0.02 && t - last.end <= 0.35) {
        last.end = Math.max(last.end, Math.min(duration, t + minSpan));
      } else {
        segs.push({
          start: t,
          end: Math.min(duration, t + minSpan),
          visible,
        });
      }
    }
    this.renderObjectTimelineTracks();
  }

  private recordObjectPromptTime(objectId: number, videoTimeSec: number): void {
    let data = this.objectTimelines.get(objectId);
    if (!data) {
      data = { promptTimes: [], segments: [] };
      this.objectTimelines.set(objectId, data);
    }
    const alreadyNear = data.promptTimes.some((pt) => Math.abs(pt - videoTimeSec) < 0.08);
    if (!alreadyNear) {
      data.promptTimes.push(videoTimeSec);
    }
    this.renderObjectTimelineTracks();
  }

  private renderObjectTimelineTracks(): void {
    if (!this.objectTimelineTracksEl) return;
    if (this.activeObjectIds.size === 0) {
      this.objectTimelineTracksEl.innerHTML =
        '<div style="font-size:0.75rem;color:#64748b;text-align:center;padding:2px 0">Scrub to any frame and click an object to start tracking — per-object timelines appear here.</div>';
      return;
    }

    const duration = this.getVideoDuration();
    const playheadPct = duration > 0 ? Math.max(0, Math.min(100, (this.sampleVideo.currentTime / duration) * 100)) : 0;

    this.objectTimelineTracksEl.innerHTML = '';
    for (const id of this.activeObjectIds) {
      const [r, g, b] = OBJECT_COLORS_RGB[(id - 1) % OBJECT_COLORS_RGB.length];
      const colorCss = `rgb(${r}, ${g}, ${b})`;
      const fadedCss = `rgba(${r}, ${g}, ${b}, 0.25)`;
      const timeline = this.objectTimelines.get(id) ?? { promptTimes: [], segments: [] };
      const isSelected = this.selectedObjectId === id;

      // Compute visible tracked time span for concise readout
      const visibleSegs = timeline.segments.filter((s) => s.visible);
      let spanLabel = '—';
      if (visibleSegs.length > 0) {
        const minStart = Math.min(...visibleSegs.map((s) => s.start));
        const maxEnd = Math.max(...visibleSegs.map((s) => s.end));
        spanLabel = `${minStart.toFixed(1)}s–${maxEnd.toFixed(1)}s`;
      }

      const row = document.createElement('div');
      row.style.cssText =
        'display:flex;align-items:center;gap:8px;font-size:0.74rem;user-select:none;' +
        `padding:2px 4px;border-radius:6px;background:${isSelected ? 'rgba(0,127,139,0.08)' : 'transparent'};`;

      const labelBtn = document.createElement('button');
      labelBtn.type = 'button';
      labelBtn.title = `Select Object #${id}`;
      labelBtn.style.cssText =
        'display:flex;align-items:center;gap:5px;border:none;background:none;padding:0;cursor:pointer;' +
        'min-width:62px;text-align:left;font-size:0.75rem;font-weight:600;color:#1e293b;';
      labelBtn.innerHTML = `
        <span style="width:9px;height:9px;border-radius:50%;background:${colorCss};display:inline-block;flex-shrink:0"></span>
        <span>Obj #${id}</span>
      `;
      labelBtn.addEventListener('click', () => {
        this.selectedObjectId = id;
        this.updatePointBudgetUI();
        this.renderTrackedObjectsList();
        this.renderObjectTimelineTracks();
        this.renderCurrentOverlay();
      });

      const barWrap = document.createElement('div');
      barWrap.title = 'Click anywhere on the timeline to jump to that frame';
      barWrap.style.cssText =
        'position:relative;flex:1;height:14px;background:#e2e8f0;border-radius:7px;overflow:hidden;cursor:pointer;';

      barWrap.addEventListener('click', (e: MouseEvent) => {
        const rect = barWrap.getBoundingClientRect();
        const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        this.selectedObjectId = id;
        this.updatePointBudgetUI();
        this.renderTrackedObjectsList();
        this.seekToTime(frac * duration);
        this.renderObjectTimelineTracks();
      });

      for (const seg of timeline.segments) {
        const leftPct = (seg.start / duration) * 100;
        const widthPct = Math.max(0.8, ((seg.end - seg.start) / duration) * 100);
        const segEl = document.createElement('div');
        segEl.style.cssText =
          `position:absolute;top:0;bottom:0;left:${leftPct}%;width:${widthPct}%;` +
          `background:${seg.visible ? colorCss : fadedCss};border-radius:3px;pointer-events:none;`;
        barWrap.appendChild(segEl);
      }

      // Draw white-bordered markers at timestamps where the user prompted this object
      for (const ptSec of timeline.promptTimes) {
        const ptPct = Math.max(0, Math.min(100, (ptSec / duration) * 100));
        const marker = document.createElement('div');
        marker.style.cssText =
          `position:absolute;top:50%;left:${ptPct}%;width:8px;height:8px;transform:translate(-50%,-50%) rotate(45deg);` +
          `background:#ffffff;border:2px solid ${colorCss};box-sizing:border-box;pointer-events:none;z-index:2;`;
        barWrap.appendChild(marker);
      }

      // Playhead line
      const playhead = document.createElement('div');
      playhead.className = 'vt-timeline-playhead';
      playhead.style.cssText =
        `position:absolute;top:0;bottom:0;left:${playheadPct}%;width:2px;background:#0f172a;` +
        'transform:translateX(-50%);pointer-events:none;z-index:3;';
      barWrap.appendChild(playhead);

      const spanEl = document.createElement('span');
      spanEl.style.cssText =
        'min-width:68px;text-align:right;font-variant-numeric:tabular-nums;color:#64748b;font-size:0.72rem;';
      spanEl.textContent = spanLabel;

      row.appendChild(labelBtn);
      row.appendChild(barWrap);
      row.appendChild(spanEl);
      this.objectTimelineTracksEl.appendChild(row);
    }
  }

  private setPointPolarity(polarity: 'positive' | 'negative'): void {
    this.pointPolarity = polarity;
    if (this.pointPositiveBtn && this.pointNegativeBtn) {
      if (polarity === 'positive') {
        this.pointPositiveBtn.style.border = '2px solid #16a34a';
        this.pointPositiveBtn.style.background = '#dcfce7';
        this.pointPositiveBtn.style.color = '#166534';
        this.pointNegativeBtn.style.border = '1px solid #cbd5e1';
        this.pointNegativeBtn.style.background = '#ffffff';
        this.pointNegativeBtn.style.color = '#475569';
      } else {
        this.pointNegativeBtn.style.border = '2px solid #dc2626';
        this.pointNegativeBtn.style.background = '#fee2e2';
        this.pointNegativeBtn.style.color = '#991b1b';
        this.pointPositiveBtn.style.border = '1px solid #cbd5e1';
        this.pointPositiveBtn.style.background = '#ffffff';
        this.pointPositiveBtn.style.color = '#475569';
      }
    }
  }

  private updatePointBudgetUI(): void {
    if (!this.pointBudgetBadge) return;
    if (this.pendingNewObjectPlaceholder) {
      this.pointBudgetBadge.textContent = `New Obj #${this.nextObjectId}: 0 / ${MAX_POINTS_PER_OBJECT} pts`;
      this.pointBudgetBadge.style.color = '#007f8b';
    } else if (this.selectedObjectId !== null && this.objectPrompts.has(this.selectedObjectId)) {
      const prompt = this.objectPrompts.get(this.selectedObjectId)!;
      const used = this.getPointUsage(prompt);
      this.pointBudgetBadge.textContent = `Refining Obj #${this.selectedObjectId}: ${used} / ${MAX_POINTS_PER_OBJECT} pts`;
      this.pointBudgetBadge.style.color = used >= MAX_POINTS_PER_OBJECT ? '#dc2626' : '#007f8b';
    } else {
      this.pointBudgetBadge.textContent = `New obj: 0 / ${MAX_POINTS_PER_OBJECT} pts`;
      this.pointBudgetBadge.style.color = '#007f8b';
    }
  }

  private switchSourceMode(mode: 'video' | 'webcam'): void {
    this.sourceMode = mode;
    const viewVideo = document.getElementById('view-video');
    const viewWebcam = document.getElementById('view-webcam');
    viewVideo?.classList.toggle('active', mode === 'video');
    viewWebcam?.classList.toggle('active', mode === 'webcam');
    if (this.presetBtn) {
      this.presetBtn.style.display = mode === 'video' ? 'flex' : 'none';
    }

    if (mode === 'video') {
      this.stopWebcam();
    } else {
      this.sampleVideo.pause();
    }
    void this.resetTrackerAsync();
  }

  private toggleSampleVideoPlayback(): void {
    if (this.sampleVideo.paused) {
      if (this.sampleVideo.ended) {
        if (this.isPresetMode) {
          void this.runCatAndYarnPreset();
          return;
        }
        this.sampleVideo.currentTime = 0;
      }
      this.sampleVideo.play().catch((err) => console.warn('Video play failed:', err));
    } else {
      this.sampleVideo.pause();
    }
  }

  private restartSampleVideo(): void {
    if (this.isPresetMode) {
      void this.runCatAndYarnPreset();
      return;
    }
    this.sampleVideo.pause();
    this.sampleVideo.currentTime = 0;
    this.lastVideoTime = -1;
    this.syncTimelineReadout(0);
    void this.resetTrackerAsync();
  }

  private handleVideoUpload(): void {
    const file = this.videoUploadInput.files?.[0];
    if (!file) return;
    if (this.uploadedVideoUrl) URL.revokeObjectURL(this.uploadedVideoUrl);
    this.uploadedVideoUrl = URL.createObjectURL(file);
    void this.resetTrackerAsync();
    this.sampleVideo.src = this.uploadedVideoUrl;
    this.sampleVideo.load();
  }

  private updatePlayPauseButton(): void {
    if (!this.playPauseBtn) return;
    if (this.sampleVideo.paused) {
      this.playPauseBtn.innerHTML = '<span class="material-icons">play_arrow</span> Play';
    } else {
      this.playPauseBtn.innerHTML = '<span class="material-icons">pause</span> Pause';
    }
  }

  private async toggleWebcam(): Promise<void> {
    if (this.webcamVideo.srcObject) {
      this.stopWebcam();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      this.webcamVideo.srcObject = stream;
      this.webcamPlaceholder.style.display = 'none';
      this.webcamButton.innerHTML = '<span class="material-icons">videocam_off</span> Disable Webcam';
      this.webcamVideo.onloadedmetadata = () => {
        this.webcamVideo.play().catch(() => {});
        this.syncOverlayDimensions(this.webcamVideo, this.webcamOverlay);
        this.startFrameLoop();
      };
      await this.webcamVideo.play().catch(() => {});
    } catch (err: any) {
      this.updateStatus(`Webcam error: ${err?.message || err}`);
    }
  }

  private stopWebcam(): void {
    const stream = this.webcamVideo?.srcObject as MediaStream | null;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      this.webcamVideo.srcObject = null;
    }
    if (this.webcamPlaceholder) this.webcamPlaceholder.style.display = 'flex';
    if (this.webcamButton) {
      this.webcamButton.innerHTML = '<span class="material-icons">videocam</span> Enable Webcam';
    }
  }

  private syncOverlayDimensions(video: HTMLVideoElement, canvas: HTMLCanvasElement): void {
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
    }
  }

  private getNormalizedPoint(
    e: PointerEvent | MouseEvent,
    video: HTMLVideoElement,
    overlay: HTMLCanvasElement,
    mirrorX: boolean
  ): Point {
    const rect = overlay.getBoundingClientRect();
    let contentLeft = rect.left;
    let contentTop = rect.top;
    let contentWidth = rect.width;
    let contentHeight = rect.height;

    // Both sample video and webcam use object-fit: contain so letterboxing must be accounted for in both modes.
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      const videoAspect = video.videoWidth / video.videoHeight;
      const boxAspect = rect.width / rect.height;
      if (videoAspect > boxAspect) {
        contentHeight = rect.width / videoAspect;
        contentTop = rect.top + (rect.height - contentHeight) / 2;
      } else {
        contentWidth = rect.height * videoAspect;
        contentLeft = rect.left + (rect.width - contentWidth) / 2;
      }
    }

    let x = (e.clientX - contentLeft) / contentWidth;
    const y = (e.clientY - contentTop) / contentHeight;
    if (mirrorX) x = 1 - x;
    return {
      x: Math.max(0, Math.min(1, x)),
      y: Math.max(0, Math.min(1, y)),
    };
  }

  private attachPointerHandlers(canvas: HTMLCanvasElement, isWebcam: boolean): void {
    const getVideo = () => (isWebcam ? this.webcamVideo : this.sampleVideo);

    canvas.addEventListener('contextmenu', (e) => {
      if (this.promptMode === 'point') {
        e.preventDefault();
      }
    });

    canvas.addEventListener('pointerdown', (e: PointerEvent) => {
      if (!this.isWorkerReady) return;
      this.cancelPendingAutoReplay();
      const isRightClick = e.button === 2;
      if (e.button !== 0 && !isRightClick) return;
      const video = getVideo();
      if (video.readyState < 1 || (video.readyState < 2 && !video.seeking)) return;

      const pt = this.getNormalizedPoint(e, video, canvas, isWebcam);
      if (this.promptMode === 'point') {
        const polarity: 'positive' | 'negative' = isRightClick || e.shiftKey ? 'negative' : this.pointPolarity;
        this.handlePointClick(pt, polarity);
        return;
      }

      if (isRightClick) return;
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch (_) {}

      this.isPointerDown = true;
      this.dragStart = pt;
      this.dragCurrent = pt;
      this.strokePoints = [pt];
      this.renderCurrentOverlay();
    });

    canvas.addEventListener('pointermove', (e: PointerEvent) => {
      if (!this.isPointerDown) return;
      const video = getVideo();
      const pt = this.getNormalizedPoint(e, video, canvas, isWebcam);
      this.dragCurrent = pt;
      if (this.promptMode === 'stroke') {
        const prev = this.strokePoints[this.strokePoints.length - 1];
        if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) > 0.004) {
          this.strokePoints.push(pt);
        }
      }
      this.renderCurrentOverlay();
    });

    canvas.addEventListener('pointerup', (e: PointerEvent) => {
      if (!this.isPointerDown) return;
      this.isPointerDown = false;
      try {
        canvas.releasePointerCapture(e.pointerId);
      } catch (_) {}

      if (this.promptMode === 'box' && this.dragStart && this.dragCurrent) {
        const left = Math.min(this.dragStart.x, this.dragCurrent.x);
        const right = Math.max(this.dragStart.x, this.dragCurrent.x);
        const top = Math.min(this.dragStart.y, this.dragCurrent.y);
        const bottom = Math.max(this.dragStart.y, this.dragCurrent.y);
        if (right - left > 0.01 && bottom - top > 0.01) {
          this.addObjectWithBox({ left, top, right, bottom });
        }
      } else if (this.promptMode === 'stroke' && this.strokePoints.length > 0) {
        this.addObjectWithStrokes([...this.strokePoints]);
      }

      this.dragStart = null;
      this.dragCurrent = null;
      this.strokePoints = [];
      this.renderCurrentOverlay();
    });
  }

  private handlePointClick(pt: Point, polarity: 'positive' | 'negative'): void {
    if (!this.worker || !this.isWorkerReady) return;
    this.isPresetMode = false;
    this.cancelPendingAutoReplay();

    const nowTime = this.sourceMode === 'video' ? this.sampleVideo.currentTime : -1;

    if (this.selectedObjectId !== null && this.activeObjectIds.has(this.selectedObjectId)) {
      const id = this.selectedObjectId;
      const existing = this.objectPrompts.get(id);
      const sameFrame =
        existing !== undefined && (this.sourceMode === 'webcam' || Math.abs(existing.frameTime - nowTime) <= 0.15);
      const prompt: ObjectPromptState = sameFrame
        ? existing
        : { positivePoints: [], negativePoints: [], frameTime: nowTime };
      const used = this.getPointUsage(prompt);
      if (used >= MAX_POINTS_PER_OBJECT) {
        this.updateStatus(
          `Object #${id} reached max ${MAX_POINTS_PER_OBJECT} points (box counts as 2). Click "+ Add Object" for another target.`
        );
        return;
      }

      if (polarity === 'positive') {
        prompt.positivePoints.push(pt);
      } else {
        prompt.negativePoints.push(pt);
      }
      this.objectPrompts.set(id, prompt);
      if (this.sourceMode === 'video') {
        this.recordObjectPromptTime(id, nowTime);
      }

      this.worker.postMessage({
        type: 'UPDATE_OBJECT',
        sessionId: this.sessionId,
        objectId: id,
        selection: {
          positivePoints: prompt.positivePoints,
          negativePoints: prompt.negativePoints,
          box: prompt.box,
        },
      });
      this.updatePointBudgetUI();
      this.renderTrackedObjectsList();
      this.requestSingleFrameTrack();
      return;
    }

    const objectId = this.nextObjectId++;
    const prompt: ObjectPromptState = {
      positivePoints: polarity === 'positive' ? [pt] : [],
      negativePoints: polarity === 'negative' ? [pt] : [],
      frameTime: nowTime,
    };
    this.pendingNewObjectPlaceholder = false;
    this.activeObjectIds.add(objectId);
    this.selectedObjectId = objectId;
    this.objectPrompts.set(objectId, prompt);
    if (this.sourceMode === 'video') {
      this.recordObjectPromptTime(objectId, nowTime);
    }

    this.worker.postMessage({
      type: 'ADD_OBJECT',
      sessionId: this.sessionId,
      objectId,
      selection: {
        positivePoints: prompt.positivePoints,
        negativePoints: prompt.negativePoints,
      },
    });
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    this.requestSingleFrameTrack();
  }

  private addObjectWithSelection(
    selection: Omit<ObjectPromptState, 'frameTime'> & { frameTime?: number },
    trackImmediately = true
  ): number {
    if (!this.worker || !this.isWorkerReady) return -1;
    const objectId = this.nextObjectId++;
    const nowTime = selection.frameTime ?? (this.sourceMode === 'video' ? this.sampleVideo.currentTime : -1);
    this.pendingNewObjectPlaceholder = false;
    this.activeObjectIds.add(objectId);
    this.selectedObjectId = objectId;
    this.objectPrompts.set(objectId, {
      positivePoints: [...selection.positivePoints],
      negativePoints: [...selection.negativePoints],
      box: selection.box,
      frameTime: nowTime,
    });
    if (this.sourceMode === 'video' && nowTime >= 0) {
      this.recordObjectPromptTime(objectId, nowTime);
    }
    this.worker.postMessage({
      type: 'ADD_OBJECT',
      sessionId: this.sessionId,
      objectId,
      selection: {
        positivePoints: selection.positivePoints,
        negativePoints: selection.negativePoints,
        box: selection.box,
      },
    });
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    if (trackImmediately) {
      this.requestSingleFrameTrack();
    }
    return objectId;
  }

  private addObjectWithBox(box: NormalizedRect): void {
    if (!this.worker || !this.isWorkerReady) return;
    this.isPresetMode = false;
    this.cancelPendingAutoReplay();
    this.addObjectWithSelection({ positivePoints: [], negativePoints: [], box }, true);
  }

  private addObjectWithStrokes(points: Point[]): void {
    if (!this.worker || !this.isWorkerReady) return;
    this.isPresetMode = false;
    this.cancelPendingAutoReplay();
    const objectId = this.nextObjectId++;
    const nowTime = this.sourceMode === 'video' ? this.sampleVideo.currentTime : -1;
    this.pendingNewObjectPlaceholder = false;
    this.activeObjectIds.add(objectId);
    this.selectedObjectId = objectId;
    this.objectPrompts.set(objectId, {
      positivePoints: [],
      negativePoints: [],
      frameTime: nowTime,
    });
    if (this.sourceMode === 'video' && nowTime >= 0) {
      this.recordObjectPromptTime(objectId, nowTime);
    }
    this.worker.postMessage({
      type: 'ADD_OBJECT_STROKES',
      sessionId: this.sessionId,
      objectId,
      strokes: { positiveStrokes: [{ points }] },
    });
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    this.requestSingleFrameTrack();
  }

  private async seekVideoToStart(video: HTMLVideoElement): Promise<void> {
    video.pause();
    if (video.readyState < 2) {
      await new Promise<void>((resolve) => {
        const onLoaded = () => {
          video.removeEventListener('loadeddata', onLoaded);
          resolve();
        };
        video.addEventListener('loadeddata', onLoaded);
      });
    }
    if (Math.abs(video.currentTime) > 0.005) {
      await new Promise<void>((resolve) => {
        const onSeeked = () => {
          video.removeEventListener('seeked', onSeeked);
          resolve();
        };
        video.addEventListener('seeked', onSeeked);
        video.currentTime = 0;
      });
    }
    await new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
  }

  public async runCatAndYarnPreset(): Promise<void> {
    if (!this.worker || !this.isWorkerReady) return;
    this.cancelPendingAutoReplay();
    if (this.sourceMode !== 'video') {
      this.switchSourceMode('video');
    }

    this.sampleVideo.pause();
    await this.resetTrackerAsync();
    this.isPresetMode = true;
    const presetSession = this.sessionId;

    await this.seekVideoToStart(this.sampleVideo);
    if (!this.worker || !this.isWorkerReady || this.sessionId !== presetSession) return;

    // Tuned box + multi-point prompts (verified against both EdgeTAM S256 & S512 across all 192 frames):
    // Object #1 (Cat): box (2 pts) + 3 positive pts (head, torso, tail) + 1 negative pt (yarn) = 6/8 pts
    // Object #2 (Yarn): box (2 pts) + 1 positive pt (yarn center) + 1 negative pt (cat paw) = 4/8 pts
    this.addObjectWithSelection(
      {
        positivePoints: [
          { x: 0.34, y: 0.32 },
          { x: 0.24, y: 0.54 },
          { x: 0.09, y: 0.67 },
        ],
        negativePoints: [{ x: 0.455, y: 0.7 }],
        box: { left: 0.04, top: 0.13, right: 0.43, bottom: 0.79 },
        frameTime: 0,
      },
      false
    );
    this.addObjectWithSelection(
      {
        positivePoints: [{ x: 0.455, y: 0.7 }],
        negativePoints: [{ x: 0.35, y: 0.74 }],
        box: { left: 0.385, top: 0.57, right: 0.535, bottom: 0.82 },
        frameTime: 0,
      },
      false
    );
    this.selectedObjectId = 1;
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    this.renderObjectTimelineTracks();

    this.lastVideoTime = this.sampleVideo.currentTime;
    await this.dispatchFrameAndWait(this.sampleVideo);

    if (this.sessionId === presetSession && this.activeObjectIds.size > 0 && this.sourceMode === 'video') {
      this.sampleVideo.play().catch(() => {});
    }
  }

  private removeObject(objectId: number): void {
    if (!this.worker || !this.isWorkerReady) return;
    this.cancelPendingAutoReplay();
    this.isPresetMode = false;
    this.activeObjectIds.delete(objectId);
    this.objectPrompts.delete(objectId);
    this.objectTimelines.delete(objectId);
    if (this.selectedObjectId === objectId) {
      const remaining = Array.from(this.activeObjectIds);
      this.selectedObjectId = remaining.length > 0 ? remaining[remaining.length - 1] : null;
    }

    // Immediately filter the deleted object out of the cached overlay result so it disappears right away.
    if (this.lastResult) {
      this.lastResult = {
        ...this.lastResult,
        objects: this.lastResult.objects.filter((o) => o.id !== objectId),
      };
    }

    this.worker.postMessage({ type: 'REMOVE_OBJECT', sessionId: this.sessionId, objectId });
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    this.renderObjectTimelineTracks();

    if (this.activeObjectIds.size === 0) {
      this.pendingRetrackAfterInFlight = false;
      this.lastResult = null;
      this.lastResultVideoTime = -1;
      this.releaseDisplayedFrameBitmap();
      this.clearOverlay();
    } else {
      this.renderCurrentOverlay();
      this.requestSingleFrameTrack();
    }
  }

  private releasePendingFrameBitmaps(): void {
    this.pendingFrameBitmaps.forEach((bmp) => bmp.close());
    this.pendingFrameBitmaps.clear();
  }

  private releaseDisplayedFrameBitmap(): void {
    if (this.lastDisplayedFrameBitmap) {
      this.lastDisplayedFrameBitmap.close();
      this.lastDisplayedFrameBitmap = null;
    }
    if (this.sampleVideo) {
      this.sampleVideo.style.opacity = '1';
    }
  }

  private clearLocalTrackingState(): void {
    this.cancelPendingAutoReplay();
    this.sessionId++;
    this.nextObjectId = 1;
    this.activeObjectIds.clear();
    this.selectedObjectId = null;
    this.pendingNewObjectPlaceholder = false;
    this.objectPrompts.clear();
    this.objectTimelines.clear();
    this.frameSeqVideoTime.clear();
    this.releasePendingFrameBitmaps();
    this.releaseDisplayedFrameBitmap();
    this.lastResult = null;
    this.lastResultVideoTime = -1;
    this.lastTimestampMs = -1;
    this.lastVideoTime = -1;
    this.isFrameInFlight = false;
    this.pendingRetrackAfterInFlight = false;
    this.pendingFrameResolvers.forEach((fn) => fn());
    this.pendingFrameResolvers.clear();
    this.clearOverlay();
    this.updatePointBudgetUI();
    this.renderTrackedObjectsList();
    this.renderObjectTimelineTracks();
  }

  private async resetTrackerAsync(): Promise<void> {
    this.isPresetMode = false;
    this.clearLocalTrackingState();
    const sid = this.sessionId;
    if (!this.worker || !this.isWorkerReady) return;
    await new Promise<void>((resolve) => {
      this.pendingResetResolvers.set(sid, resolve);
      this.worker!.postMessage({ type: 'RESET', sessionId: sid });
    });
  }

  private setViewportLoadingText(text: string | null): void {
    const viewport = this.container.querySelector('.viewport') || document.querySelector('.viewport');
    if (!viewport) return;
    if (text) {
      viewport.setAttribute('data-loading-text', text);
    } else {
      viewport.removeAttribute('data-loading-text');
    }
  }

  protected override async initializeTask(): Promise<void> {
    this.hasEnteredInitStage = false;
    await super.initializeTask();
    const phase = this.modelSelector?.getPhase() ?? 'initializing';
    this.setViewportLoadingText(phase === 'downloading' ? 'Loading Model...' : 'Initializing Task...');
  }

  protected override handleLoadProgress(data: any): void {
    if (this.hasEnteredInitStage) return;
    const loaded: number = data.loaded ?? 0;
    let total: number = data.total ?? 0;
    const modelUrl = this.resolveModelUrl(this.currentModel);
    const knownTotal = modelUrl ? getKnownModelSize(modelUrl) : undefined;
    if (knownTotal && (total <= 0 || loaded > total)) {
      total = knownTotal;
    }
    if (data.progress !== undefined) {
      const pct = Math.min(100, Math.round(data.progress * 100));
      this.modelSelector?.showProgress(pct, 100);
      this.setViewportLoadingText(`Loading Model... ${pct}%`);
    } else if (loaded > 0) {
      this.modelSelector?.showProgress(loaded, total);
      if (total > 0) {
        const pct = Math.min(100, Math.round((loaded / total) * 100));
        this.setViewportLoadingText(`Loading Model... ${pct}%`);
      } else {
        this.setViewportLoadingText(`Loading Model... ${(loaded / (1024 * 1024)).toFixed(1)} MB`);
      }
    }
  }

  protected override handleInitDone(data?: any): void {
    this.hasEnteredInitStage = false;
    const viewport = this.container.querySelector('.viewport') || document.querySelector('.viewport');
    viewport?.classList.remove('initializing-task');
    this.setViewportLoadingText(null);
    super.handleInitDone(data);
    this.clearLocalTrackingState();
    this.syncOverlayDimensions(this.sampleVideo, this.videoOverlay);
    this.startFrameLoop();
  }

  protected override handleWorkerMessage(event: MessageEvent): void {
    const { type } = event.data;

    if (type === 'INIT_STAGE') {
      this.hasEnteredInitStage = true;
      const stageText = event.data.status || 'Initializing Task...';
      this.modelSelector?.hideProgress();
      const viewport = this.container.querySelector('.viewport') || document.querySelector('.viewport');
      viewport?.classList.add('initializing-task');
      this.setViewportLoadingText(stageText);
      this.updateStatus(stageText);
      return;
    }

    if (type === 'TRACKER_RESET') {
      const sid = event.data.sessionId as number | undefined;
      if (sid !== undefined && this.pendingResetResolvers.has(sid)) {
        const fn = this.pendingResetResolvers.get(sid)!;
        this.pendingResetResolvers.delete(sid);
        fn();
      }
      return;
    }

    if (type === 'TRACK_RESULT') {
      const payload = event.data as TrackResultPayload;
      const matchedBitmap = this.pendingFrameBitmaps.get(payload.frameSeq) ?? null;
      this.pendingFrameBitmaps.delete(payload.frameSeq);

      if (payload.sessionId !== undefined && payload.sessionId !== this.sessionId) {
        matchedBitmap?.close();
        return;
      }
      this.isFrameInFlight = false;

      // Filter out any objects that were deleted while this frame was in flight.
      const filteredObjects = payload.objects.filter((o) => this.activeObjectIds.has(o.id));
      const frameVideoTime = this.frameSeqVideoTime.get(payload.frameSeq);
      this.frameSeqVideoTime.delete(payload.frameSeq);

      if (this.activeObjectIds.size === 0) {
        matchedBitmap?.close();
        this.lastResult = null;
        this.releaseDisplayedFrameBitmap();
        this.clearOverlay();
        this.renderTrackedObjectsList();
        return;
      }

      const filteredPayload: TrackResultPayload = { ...payload, objects: filteredObjects };
      this.lastResult = filteredPayload;

      if (matchedBitmap) {
        if (this.lastDisplayedFrameBitmap) {
          this.lastDisplayedFrameBitmap.close();
        }
        this.lastDisplayedFrameBitmap = matchedBitmap;
      }

      if (this.sourceMode === 'video' && frameVideoTime !== undefined) {
        this.lastResultVideoTime = frameVideoTime;
        this.recordTimelineObservation(frameVideoTime, filteredObjects);
      }

      const avgTime = this.updateInferenceTime(payload.inferenceTime);
      this.publishTestResult('mask_tracker', () => ({
        timestampMs: payload.timestampMs,
        inferenceTimeMs: payload.inferenceTime,
        objects: filteredObjects.map((o) => ({
          id: o.id,
          score: o.score,
          iouPrediction: o.iouPrediction,
          boundingBox: o.boundingBox,
        })),
      }));
      // Use "Done in Xms" so InferenceTimer keeps the live numeric latency badge visible (matching BaseVisionTask).
      this.updateStatus(`Done in ${Math.round(avgTime)}ms`);
      this.renderCurrentOverlay();
      this.renderTrackedObjectsList();

      const key = `${payload.sessionId ?? 0}:${payload.frameSeq}`;
      if (this.pendingFrameResolvers.has(key)) {
        const fn = this.pendingFrameResolvers.get(key)!;
        this.pendingFrameResolvers.delete(key);
        fn();
      }

      if (this.pendingRetrackAfterInFlight) {
        this.pendingRetrackAfterInFlight = false;
        this.requestSingleFrameTrack();
      }
      return;
    }

    if (type === 'OBJECT_UPDATED') {
      return;
    }

    if (type === 'ERROR') {
      this.isFrameInFlight = false;
      this.pendingResetResolvers.forEach((fn) => fn());
      this.pendingResetResolvers.clear();
      this.pendingFrameResolvers.forEach((fn) => fn());
      this.pendingFrameResolvers.clear();
    }

    super.handleWorkerMessage(event);
  }

  private getActiveVideoAndOverlay(): {
    video: HTMLVideoElement;
    overlay: HTMLCanvasElement;
    ctx: CanvasRenderingContext2D;
  } {
    if (this.sourceMode === 'webcam') {
      return { video: this.webcamVideo, overlay: this.webcamOverlay, ctx: this.webcamOverlayCtx };
    }
    return { video: this.sampleVideo, overlay: this.videoOverlay, ctx: this.videoOverlayCtx };
  }

  private startFrameLoop(): void {
    if (this.rafId !== undefined) return;
    const tick = () => {
      this.rafId = window.requestAnimationFrame(tick);
      if (this.sourceMode === 'video' && !this.isScrubbing && !this.sampleVideo.paused) {
        this.syncTimelineReadout(this.sampleVideo.currentTime);
      }
      if (!this.isWorkerReady || this.isFrameInFlight || this.activeObjectIds.size === 0) return;

      const { video } = this.getActiveVideoAndOverlay();
      if (video.readyState < 2) return;
      if (this.sourceMode === 'video') {
        if (video.paused || video.ended) return;
        if (video.currentTime === this.lastVideoTime) return;
        this.lastVideoTime = video.currentTime;
      } else {
        if (!video.srcObject) return;
      }

      this.dispatchCurrentFrame(video);
    };
    this.rafId = window.requestAnimationFrame(tick);
  }

  private requestSingleFrameTrack(): void {
    if (!this.isWorkerReady || this.activeObjectIds.size === 0) return;
    if (this.isFrameInFlight) {
      this.pendingRetrackAfterInFlight = true;
      return;
    }
    const { video } = this.getActiveVideoAndOverlay();
    if (video.readyState < 1) return;
    if (video.seeking || video.readyState < 2) {
      const onReady = () => {
        video.removeEventListener('seeked', onReady);
        video.removeEventListener('loadeddata', onReady);
        this.requestSingleFrameTrack();
      };
      video.addEventListener('seeked', onReady, { once: true });
      video.addEventListener('loadeddata', onReady, { once: true });
      return;
    }
    this.dispatchCurrentFrame(video);
  }

  private dispatchFrameAndWait(video: HTMLVideoElement): Promise<void> {
    const sid = this.sessionId;
    const seq = this.frameSeq + 1;
    const key = `${sid}:${seq}`;
    return new Promise<void>((resolve) => {
      this.pendingFrameResolvers.set(key, resolve);
      this.dispatchCurrentFrame(video);
    });
  }

  private dispatchCurrentFrame(video: HTMLVideoElement): void {
    if (!this.worker || this.isFrameInFlight) return;
    this.isFrameInFlight = true;
    const sid = this.sessionId;
    const nowMs = Math.round(performance.now());
    const timestampMs = nowMs > this.lastTimestampMs ? nowMs : this.lastTimestampMs + 1;
    this.lastTimestampMs = timestampMs;
    const seq = ++this.frameSeq;
    if (this.sourceMode === 'video') {
      this.frameSeqVideoTime.set(seq, video.currentTime);
    }

    createImageBitmap(video)
      .then(async (displayBitmap) => {
        if (!this.worker || this.sessionId !== sid) {
          displayBitmap.close();
          this.frameSeqVideoTime.delete(seq);
          if (this.sessionId === sid) this.isFrameInFlight = false;
          return;
        }
        // Clone from the exact same captured frame so the main thread can composite
        // (video frame + mask) atomically with zero frame lag when TRACK_RESULT returns.
        let workerBitmap: ImageBitmap;
        try {
          workerBitmap = await createImageBitmap(displayBitmap);
        } catch (err) {
          displayBitmap.close();
          throw err;
        }
        if (!this.worker || this.sessionId !== sid) {
          displayBitmap.close();
          workerBitmap.close();
          this.frameSeqVideoTime.delete(seq);
          if (this.sessionId === sid) this.isFrameInFlight = false;
          return;
        }
        if (this.sourceMode === 'video') {
          this.pendingFrameBitmaps.set(seq, displayBitmap);
        } else {
          displayBitmap.close();
        }
        this.worker.postMessage(
          {
            type: 'TRACK_FRAME',
            sessionId: sid,
            bitmap: workerBitmap,
            timestampMs,
            frameSeq: seq,
          },
          [workerBitmap]
        );
      })
      .catch((err) => {
        console.error('Failed to capture video frame:', err);
        this.frameSeqVideoTime.delete(seq);
        const staleBmp = this.pendingFrameBitmaps.get(seq);
        if (staleBmp) {
          staleBmp.close();
          this.pendingFrameBitmaps.delete(seq);
        }
        if (this.sessionId === sid) this.isFrameInFlight = false;
        const key = `${sid}:${seq}`;
        if (this.pendingFrameResolvers.has(key)) {
          const fn = this.pendingFrameResolvers.get(key)!;
          this.pendingFrameResolvers.delete(key);
          fn();
        }
      });
  }

  private clearOverlay(): void {
    if (this.sampleVideo) {
      this.sampleVideo.style.opacity = '1';
    }
    this.videoOverlayCtx?.clearRect(0, 0, this.videoOverlay.width, this.videoOverlay.height);
    this.webcamOverlayCtx?.clearRect(0, 0, this.webcamOverlay.width, this.webcamOverlay.height);
  }

  private renderCurrentOverlay(): void {
    const { video, overlay, ctx } = this.getActiveVideoAndOverlay();
    this.syncOverlayDimensions(video, overlay);
    const w = overlay.width;
    const h = overlay.height;
    ctx.clearRect(0, 0, w, h);

    const res = this.lastResult;
    const resultMatchesCurrentFrame =
      this.sourceMode === 'webcam' ||
      !this.sampleVideo.paused ||
      Math.abs(this.sampleVideo.currentTime - this.lastResultVideoTime) <= 0.25;

    // Frame-locked compositing in video mode: draw the exact captured video frame that produced `res`
    // underneath its mask so there is 0-frame lag between moving objects and their masks.
    if (
      this.sourceMode === 'video' &&
      res &&
      resultMatchesCurrentFrame &&
      this.lastDisplayedFrameBitmap &&
      this.activeObjectIds.size > 0
    ) {
      this.sampleVideo.style.opacity = '0';
      ctx.drawImage(this.lastDisplayedFrameBitmap, 0, 0, w, h);
    } else if (this.sourceMode === 'video') {
      this.sampleVideo.style.opacity = '1';
    }

    const mirrorX = this.sourceMode === 'webcam';
    if (res && resultMatchesCurrentFrame) {
      if (this.maskType === 'CATEGORY_MASK' && res.categoryMaskBuffer && res.categoryMaskWidth > 0) {
        const rgba = new Uint8ClampedArray(res.categoryMaskBuffer);
        this.drawRgbaBufferToOverlay(ctx, rgba, res.categoryMaskWidth, res.categoryMaskHeight, w, h, null, mirrorX);
      } else if (this.maskType === 'OBJECT_MASKS') {
        for (const obj of res.objects) {
          if (!obj.maskBuffer || obj.maskWidth <= 0 || obj.maskHeight <= 0) continue;
          const color = OBJECT_COLORS_RGB[(obj.id - 1) % OBJECT_COLORS_RGB.length];
          const src = new Uint8ClampedArray(obj.maskBuffer);
          this.drawRgbaBufferToOverlay(ctx, src, obj.maskWidth, obj.maskHeight, w, h, color, mirrorX);
        }
      }

      for (const obj of res.objects) {
        const [r, g, b] = OBJECT_COLORS_RGB[(obj.id - 1) % OBJECT_COLORS_RGB.length];
        const colorCss = `rgb(${r}, ${g}, ${b})`;
        const bb = obj.boundingBox;
        const x = (mirrorX ? 1 - bb.right : bb.left) * w;
        const y = bb.top * h;
        const bw = (bb.right - bb.left) * w;
        const bh = (bb.bottom - bb.top) * h;
        if (bw <= 2 || bh <= 2) continue;

        ctx.strokeStyle = colorCss;
        ctx.lineWidth = Math.max(2, Math.round(w / 320));
        ctx.strokeRect(x, y, bw, bh);

        const label = `ID ${obj.id} • IoU ${obj.iouPrediction.toFixed(2)}`;
        const fontSize = Math.max(14, Math.round(w / 56));
        ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;
        const textWidth = ctx.measureText(label).width;
        const padX = 8;
        const boxH = fontSize + 10;
        const labelY = Math.max(0, y - boxH - 2);
        ctx.fillStyle = colorCss;
        ctx.fillRect(x, labelY, textWidth + padX * 2, boxH);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x + padX, labelY + fontSize + 2);
      }
    }

    if (this.sourceMode === 'video' && this.sampleVideo.paused && this.selectedObjectId !== null) {
      const prompt = this.objectPrompts.get(this.selectedObjectId);
      if (prompt && Math.abs(prompt.frameTime - this.sampleVideo.currentTime) <= 0.15) {
        this.drawPromptMarkers(ctx, prompt, w, h);
      }
    }

    if (this.isPointerDown && this.promptMode === 'box' && this.dragStart && this.dragCurrent) {
      const minX = Math.min(this.dragStart.x, this.dragCurrent.x);
      const maxX = Math.max(this.dragStart.x, this.dragCurrent.x);
      const x = (mirrorX ? 1 - maxX : minX) * w;
      const y = Math.min(this.dragStart.y, this.dragCurrent.y) * h;
      const bw = (maxX - minX) * w;
      const bh = Math.abs(this.dragCurrent.y - this.dragStart.y) * h;
      ctx.save();
      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 3;
      ctx.setLineDash([8, 4]);
      ctx.strokeRect(x, y, bw, bh);
      ctx.restore();
    } else if (this.isPointerDown && this.promptMode === 'stroke' && this.strokePoints.length > 1) {
      const toDrawX = (nx: number) => (mirrorX ? 1 - nx : nx) * w;
      ctx.save();
      ctx.strokeStyle = '#00e5ff';
      ctx.lineWidth = 5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(toDrawX(this.strokePoints[0].x), this.strokePoints[0].y * h);
      for (let i = 1; i < this.strokePoints.length; i++) {
        ctx.lineTo(toDrawX(this.strokePoints[i].x), this.strokePoints[i].y * h);
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  private drawPromptMarkers(ctx: CanvasRenderingContext2D, prompt: ObjectPromptState, w: number, h: number): void {
    const radius = Math.max(8, Math.round(w / 110));
    const drawDot = (pt: Point, fill: string, symbol: '+' | '−') => {
      const cx = pt.x * w;
      const cy = pt.y * h;
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.font = `700 ${Math.round(radius * 1.4)}px Inter, system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(symbol, cx, cy + 1);
      ctx.restore();
    };

    for (const pt of prompt.positivePoints) drawDot(pt, '#16a34a', '+');
    for (const pt of prompt.negativePoints) drawDot(pt, '#dc2626', '−');
  }

  private drawRgbaBufferToOverlay(
    targetCtx: CanvasRenderingContext2D,
    srcRgba: Uint8ClampedArray,
    mw: number,
    mh: number,
    targetW: number,
    targetH: number,
    tintRgb: [number, number, number] | null,
    mirrorX = false
  ): void {
    if (this.maskScratchCanvas.width !== mw || this.maskScratchCanvas.height !== mh) {
      this.maskScratchCanvas.width = mw;
      this.maskScratchCanvas.height = mh;
    }

    const out = new Uint8ClampedArray(mw * mh * 4);
    if (tintRgb) {
      const [r, g, b] = tintRgb;
      for (let y = 0; y < mh; y++) {
        const rowOff = y * mw;
        for (let x = 0; x < mw; x++) {
          const idx = (rowOff + x) * 4;
          if (srcRgba[idx] > 127) {
            const isEdge =
              x <= 1 ||
              x >= mw - 2 ||
              y <= 1 ||
              y >= mh - 2 ||
              srcRgba[(rowOff + x - 2) * 4] <= 127 ||
              srcRgba[(rowOff + x + 2) * 4] <= 127 ||
              srcRgba[((y - 2) * mw + x) * 4] <= 127 ||
              srcRgba[((y + 2) * mw + x) * 4] <= 127;
            out[idx] = isEdge ? Math.min(255, r + 40) : r;
            out[idx + 1] = isEdge ? Math.min(255, g + 40) : g;
            out[idx + 2] = isEdge ? Math.min(255, b + 40) : b;
            out[idx + 3] = isEdge ? 235 : 125;
          }
        }
      }
    } else {
      for (let i = 0; i < srcRgba.length; i += 4) {
        if (srcRgba[i] > 0 || srcRgba[i + 1] > 0 || srcRgba[i + 2] > 0) {
          out[i] = srcRgba[i];
          out[i + 1] = srcRgba[i + 1];
          out[i + 2] = srcRgba[i + 2];
          out[i + 3] = Math.min(180, srcRgba[i + 3] || 150);
        }
      }
    }

    const imgData = new ImageData(out, mw, mh);
    this.maskScratchCtx.putImageData(imgData, 0, 0);
    if (mirrorX) {
      targetCtx.save();
      targetCtx.translate(targetW, 0);
      targetCtx.scale(-1, 1);
      targetCtx.drawImage(this.maskScratchCanvas, 0, 0, targetW, targetH);
      targetCtx.restore();
    } else {
      targetCtx.drawImage(this.maskScratchCanvas, 0, 0, targetW, targetH);
    }
  }

  private renderTrackedObjectsList(): void {
    if (!this.trackedObjectsListEl) return;

    const resultById = new Map<number, TrackedObjectRenderData>();
    if (this.lastResult) {
      for (const obj of this.lastResult.objects) {
        resultById.set(obj.id, obj);
      }
    }

    // Build a structural key so per-frame IoU updates patch text in place instead of
    // wiping innerHTML every 25-40ms (which would destroy the '×' delete button mid-click!).
    const ids = Array.from(this.activeObjectIds);
    const structureParts = ids.map((id) => {
      const p = this.objectPrompts.get(id);
      return `${id}:${p ? `${p.positivePoints.length},${p.negativePoints.length},${p.box ? 1 : 0}` : ''}`;
    });
    const structureKey = `${structureParts.join('|')}|sel=${this.selectedObjectId}|ph=${this.pendingNewObjectPlaceholder ? this.nextObjectId : 0}|pm=${this.promptMode}`;

    if (structureKey === this.lastTrackedListStructureKey) {
      for (const id of ids) {
        const iouEl = this.trackedObjectsListEl.querySelector<HTMLElement>(`[data-iou-id="${id}"]`);
        if (iouEl) {
          const info = resultById.get(id);
          iouEl.textContent = info ? `IoU ${info.iouPrediction.toFixed(2)}` : 'initializing...';
        }
      }
      return;
    }
    this.lastTrackedListStructureKey = structureKey;

    if (this.activeObjectIds.size === 0 && !this.pendingNewObjectPlaceholder) {
      this.trackedObjectsListEl.innerHTML = '<span>No objects selected yet. Click the video to track Object #1.</span>';
      return;
    }

    this.trackedObjectsListEl.innerHTML = '';
    for (const id of this.activeObjectIds) {
      const [r, g, b] = OBJECT_COLORS_RGB[(id - 1) % OBJECT_COLORS_RGB.length];
      const info = resultById.get(id);
      const prompt = this.objectPrompts.get(id);
      const usedPts = this.getPointUsage(prompt);
      const isSelected = !this.pendingNewObjectPlaceholder && this.selectedObjectId === id;

      const chip = document.createElement('div');
      chip.style.cssText =
        'display:flex;align-items:center;justify-content:space-between;padding:6px 10px;' +
        `border-radius:6px;background:${isSelected ? '#e0f2f1' : 'var(--bg-secondary, #f1f5f9)'};` +
        `border:${isSelected ? '1.5px solid #007f8b' : '1.5px solid transparent'};` +
        'font-size:0.8rem;cursor:pointer;';
      const iouText = info ? `IoU ${info.iouPrediction.toFixed(2)}` : 'initializing...';
      const ptsDetail = prompt
        ? `+${prompt.positivePoints.length}/−${prompt.negativePoints.length}${prompt.box ? '+box' : ''} (${usedPts}/${MAX_POINTS_PER_OBJECT})`
        : '';
      const refiningBadge =
        isSelected && this.promptMode === 'point'
          ? '<span data-refining-badge="true" style="display:inline-block;margin-top:2px;margin-left:16px;padding:1px 6px;border-radius:4px;background:#007f8b;color:#ffffff;font-size:0.68rem;font-weight:600;width:fit-content">Refining · click adds pts</span>'
          : '';

      chip.innerHTML = `
        <span style="display:flex;flex-direction:column;gap:2px;color:var(--text-main)">
          <span style="display:flex;align-items:center;gap:6px">
            <span style="width:10px;height:10px;border-radius:50%;background:rgb(${r},${g},${b});display:inline-block"></span>
            <strong>Object #${id}</strong>
            <span data-iou-id="${id}" style="color:var(--text-secondary)">${iouText}</span>
          </span>
          <span style="font-size:0.72rem;color:#64748b;padding-left:16px">${ptsDetail}</span>
          ${refiningBadge}
        </span>
        <button data-remove-id="${id}" title="Remove object"
          style="border:none;background:none;color:var(--text-secondary);cursor:pointer;font-size:16px;line-height:1;padding:4px 6px">×</button>
      `;

      chip.addEventListener('click', (e) => {
        if ((e.target as HTMLElement).closest('button')) return;
        this.pendingNewObjectPlaceholder = false;
        this.selectedObjectId = id;
        this.updatePointBudgetUI();
        this.renderTrackedObjectsList();
        this.renderObjectTimelineTracks();
        this.renderCurrentOverlay();
      });

      chip.querySelector('button')?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.removeObject(id);
      });
      this.trackedObjectsListEl.appendChild(chip);
    }

    // Show dashed placeholder card when user clicked "+ New Object"
    if (this.pendingNewObjectPlaceholder) {
      const nextId = this.nextObjectId;
      const [r, g, b] = OBJECT_COLORS_RGB[(nextId - 1) % OBJECT_COLORS_RGB.length];
      const placeholder = document.createElement('div');
      placeholder.id = 'new-object-placeholder';
      placeholder.style.cssText =
        'display:flex;align-items:center;justify-content:space-between;padding:6px 10px;' +
        'border-radius:6px;background:#f0fdfa;border:1.5px dashed #007f8b;font-size:0.8rem;';
      placeholder.innerHTML = `
        <span style="display:flex;flex-direction:column;gap:2px;color:#0f766e">
          <span style="display:flex;align-items:center;gap:6px">
            <span style="width:10px;height:10px;border-radius:50%;background:rgb(${r},${g},${b});opacity:0.65;display:inline-block"></span>
            <strong>Object #${nextId}</strong>
            <span style="font-size:0.74rem;color:#0d9488">waiting for click...</span>
          </span>
          <span style="font-size:0.72rem;color:#64748b;padding-left:16px">Click video or webcam to select (0/${MAX_POINTS_PER_OBJECT})</span>
        </span>
        <button id="cancel-new-object-btn" title="Cancel new object"
          style="border:none;background:none;color:#64748b;cursor:pointer;font-size:16px;line-height:1">×</button>
      `;
      placeholder.querySelector('#cancel-new-object-btn')?.addEventListener('click', () => {
        this.pendingNewObjectPlaceholder = false;
        const remaining = Array.from(this.activeObjectIds);
        this.selectedObjectId = remaining.length > 0 ? remaining[remaining.length - 1] : null;
        this.updatePointBudgetUI();
        this.renderTrackedObjectsList();
      });
      this.trackedObjectsListEl.appendChild(placeholder);
    }
  }

  public override cleanup(): void {
    this.cancelPendingAutoReplay();
    this.releasePendingFrameBitmaps();
    this.releaseDisplayedFrameBitmap();
    if (this.rafId !== undefined) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = undefined;
    }
    this.stopWebcam();
    this.sampleVideo?.pause();
    if (this.uploadedVideoUrl) {
      URL.revokeObjectURL(this.uploadedVideoUrl);
      this.uploadedVideoUrl = null;
    }
    super.cleanup();
  }
}

let activeTask: MaskTrackerTask | null = null;

const HF_MODEL_BASE_URL = 'https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM/resolve/main';

export async function setupMaskTracker(container: HTMLElement) {
  activeTask = new MaskTrackerTask({
    container,
    template,
    defaultModelName: 'EdgeTAM S256 FP16',
    defaultModelUrl: `${HF_MODEL_BASE_URL}/edgetam_S256_m2_fp16.task`,
    models: {
      'EdgeTAM S256 FP16': `${HF_MODEL_BASE_URL}/edgetam_S256_m2_fp16.task`,
      'EdgeTAM S512 FP16': `${HF_MODEL_BASE_URL}/edgetam_S512_m2_fp16.task`,
      'EdgeTAM S512 M7 FP16': `${HF_MODEL_BASE_URL}/edgetam_S512_m7_fp16.task`,
      'EdgeTAM S1024 FP16': `${HF_MODEL_BASE_URL}/edgetam_S1024_m2_fp16.task`,
    },
    workerFactory: () => new Worker(new URL('../workers/mask-tracker.worker.ts', import.meta.url), { type: 'module' }),
    defaultDelegate: 'GPU',
  });
  await activeTask.initialize();
}

export function cleanupMaskTracker() {
  if (activeTask) {
    activeTask.cleanup();
    activeTask = null;
  }
}
