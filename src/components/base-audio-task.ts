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

import { ViewToggle } from './view-toggle';
import { BaseTask, BaseTaskOptions } from './base-task';

export interface BaseAudioTaskOptions extends BaseTaskOptions {}

declare interface WindowWithWebkitAudio extends Window {
  webkitAudioContext?: typeof AudioContext;
}

export abstract class BaseAudioTask extends BaseTask {
  protected runningMode: 'AUDIO_STREAM' | 'AUDIO_CLIPS' = 'AUDIO_STREAM';

  protected audioContext: AudioContext | undefined;
  protected scriptProcessor: ScriptProcessorNode | undefined;
  protected mediaStreamSource: MediaStreamAudioSourceNode | undefined;
  protected stream: MediaStream | undefined;
  protected isRecording = false;
  private isStartingRecording = false;
  private recordingGeneration = 0;

  public override async initialize(): Promise<void> {
    await super.initialize();

    this.setupAudioViewToggle();
    this.setupAudioUpload();
    this.setupRecordButton();
  }

  protected setupAudioViewToggle(): void {
    const viewMic = document.getElementById('view-microphone');
    const viewFile = document.getElementById('view-file');

    if (!viewMic || !viewFile) return;

    const switchView = (mode: 'MIC' | 'FILE'): void => {
      if (mode === 'MIC') {
        viewMic.classList.add('active');
        viewFile.classList.remove('active');
        this.runningMode = 'AUDIO_STREAM';
      } else {
        viewMic.classList.remove('active');
        viewFile.classList.add('active');
        this.runningMode = 'AUDIO_CLIPS';
        this.stopRecording();
      }
      this.clearResults();
      this.onViewSwitched(mode);
    };

    new ViewToggle(
      'view-mode-toggle',
      [
        { label: 'Microphone', value: 'mic' },
        { label: 'Audio File', value: 'file' },
      ],
      'mic',
      (value) => {
        switchView(value === 'mic' ? 'MIC' : 'FILE');
      }
    );
  }

  protected setupAudioUpload(): void {
    const audioUpload = document.getElementById('audio-upload');
    const dropzone = document.querySelector<HTMLElement>('.upload-dropzone');

    if (dropzone) {
      dropzone.addEventListener('click', (e) => {
        const target = e.target;
        if (target instanceof HTMLElement && (target.closest('audio') || target.closest('button'))) return;
        if (audioUpload instanceof HTMLInputElement) audioUpload.click();
      });

      dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.style.borderColor = 'var(--primary)';
        dropzone.style.backgroundColor = '#e3f2fd';
      });

      dropzone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.style.borderColor = '#ccc';
        dropzone.style.backgroundColor = '#f8f9fa';
      });

      dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.style.borderColor = '#ccc';
        dropzone.style.backgroundColor = '#f8f9fa';

        const files = e.dataTransfer?.files;
        if (files && files.length > 0) {
          this.handleFileSelect(files[0]);
        }
      });
    }

    if (audioUpload instanceof HTMLInputElement) {
      audioUpload.addEventListener('change', (e) => {
        const input = e.target;
        const file = input instanceof HTMLInputElement ? input.files?.[0] : undefined;
        if (file) this.handleFileSelect(file);
      });
    }
  }

  protected setupRecordButton(): void {
    const recordButton = document.getElementById('recordButton');
    if (recordButton instanceof HTMLButtonElement) {
      recordButton.addEventListener('click', this.toggleRecording.bind(this));
    }
  }

  protected handleFileSelect(file: File): void {
    const player = document.getElementById('audio-player');
    const previewContainer = document.getElementById('audio-preview-container');
    const dropzoneContent = document.querySelector<HTMLElement>('.dropzone-content');

    if (player instanceof HTMLAudioElement && previewContainer && dropzoneContent) {
      player.src = URL.createObjectURL(file);
      previewContainer.style.display = 'flex';
      previewContainer.style.flexDirection = 'column';
      previewContainer.style.alignItems = 'center';
      previewContainer.style.justifyContent = 'center';
      dropzoneContent.style.display = 'none';

      this.onAudioFileLoaded(file);
    }
  }

  private setRecordButtonState(recording: boolean): void {
    const recordButton = document.getElementById('recordButton');
    if (!(recordButton instanceof HTMLButtonElement)) return;
    recordButton.innerHTML = recording
      ? '<span class="material-icons">stop</span> Stop Recording'
      : '<span class="material-icons">mic</span> Start Recording';
    recordButton.classList.toggle('recording', recording);
  }

  private releaseLocalCapture(stream: MediaStream | undefined, audioContext: AudioContext | undefined): void {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    if (audioContext && audioContext.state !== 'closed') {
      void audioContext.close().catch(() => {});
    }
  }

  protected async toggleRecording(): Promise<void> {
    if (this.isRecording || this.isStartingRecording) {
      this.stopRecording();
      this.setRecordButtonState(false);
    } else {
      await this.startRecording();
      this.setRecordButtonState(this.isRecording);
    }
  }

  protected async startRecording(): Promise<void> {
    if (this.isRecording || this.isStartingRecording) return;
    const generation = ++this.recordingGeneration;
    this.isStartingRecording = true;

    let localStream: MediaStream | undefined;
    let localAudioContext: AudioContext | undefined;
    try {
      const AudioCtx = window.AudioContext || (window as WindowWithWebkitAudio).webkitAudioContext;
      if (!AudioCtx) {
        throw new Error('Web Audio API is not supported in this browser.');
      }
      // Create within the user-gesture turn before awaiting getUserMedia so
      // Safari/WebKit allows resuming the context once permission resolves.
      localAudioContext = new AudioCtx({ sampleRate: 16000 });
      localStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (generation !== this.recordingGeneration) {
        this.releaseLocalCapture(localStream, localAudioContext);
        return;
      }
      if (localAudioContext.state === 'suspended') {
        await localAudioContext.resume();
        if (generation !== this.recordingGeneration) {
          this.releaseLocalCapture(localStream, localAudioContext);
          return;
        }
      }

      const source = localAudioContext.createMediaStreamSource(localStream);
      const scriptProcessor = localAudioContext.createScriptProcessor(4096, 1, 1);
      source.connect(scriptProcessor);

      const gainNode = localAudioContext.createGain();
      gainNode.gain.value = 0;
      scriptProcessor.connect(gainNode);
      gainNode.connect(localAudioContext.destination);

      const activeContext = localAudioContext;
      scriptProcessor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0);
        this.processAudioData(inputData, activeContext.sampleRate);
      };

      this.audioContext = localAudioContext;
      this.stream = localStream;
      this.mediaStreamSource = source;
      this.scriptProcessor = scriptProcessor;
      this.isRecording = true;
      this.updateStatus('Recording...');
    } catch (err) {
      console.error('Failed to start recording', err);
      this.releaseLocalCapture(localStream, localAudioContext);
      if (generation === this.recordingGeneration) {
        this.setRecordButtonState(false);
        this.updateStatus('Mic Error');
      }
    } finally {
      if (generation === this.recordingGeneration) {
        this.isStartingRecording = false;
      }
    }
  }

  protected stopRecording(): void {
    this.recordingGeneration++;
    this.isStartingRecording = false;

    if (this.scriptProcessor) {
      this.scriptProcessor.disconnect();
      this.scriptProcessor.onaudioprocess = null;
      this.scriptProcessor = undefined;
    }
    if (this.mediaStreamSource) {
      this.mediaStreamSource.disconnect();
      this.mediaStreamSource = undefined;
    }
    this.releaseLocalCapture(this.stream, this.audioContext);
    this.stream = undefined;
    this.audioContext = undefined;
    this.isRecording = false;
    this.setRecordButtonState(false);
    this.updateStatus('Ready');
    this.clearResults();
  }

  public override cleanup(): void {
    this.stopRecording();
    super.cleanup();
  }

  protected override getWorkerInitParamsInner(): Record<string, any> {
    return {
      runningMode: this.runningMode,
      ...this.getWorkerInitParams(),
    };
  }

  protected onViewSwitched(_: 'MIC' | 'FILE'): void {}
  protected abstract clearResults(): void;
  protected abstract onAudioFileLoaded(file: File): void;
  protected abstract processAudioData(data: Float32Array, sampleRate: number): void;
}
