import './styles.css';
import { FaceTracker } from './face/faceTracker';
import { ThreeFaceStage } from './face/threeStage';
import { BlendshapeSmoother, LandmarkSmoother, type Point3D } from './filters/oneEuroFilter';
import {
  PRESETS,
  getPresetShaderParams,
  matchPresetByQuery,
} from './presets/presetRegistry';
import {
  clearPortraitCache,
  deleteCachedPortrait,
  getCachedPortrait,
  listCachedPortraits,
  loadApiConfig,
  loadRenderSettings,
  saveApiConfig,
  saveCachedPortrait,
  saveRenderSettings,
} from './storage/portraitCache';
import {
  generateCharacterPortrait,
  importLocalPortraitFile,
  transcribeAudioWithFal,
} from './ai/portraitGenerator';
import { VoiceController, parseVoiceCommand } from './voice/voiceController';
import type {
  ActiveCharacter,
  ApiConfig,
  ApiProvider,
  BlendshapeMap,
  PortraitRecord,
  PresetId,
  RenderSettings,
} from './types';

function $(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required element #${id}`);
  return el;
}

const LOCAL_NEURAL_URL = 'http://127.0.0.1:8765';

interface LocalHealthResponse {
  ok: boolean;
  engine: string;
  fps: number;
  activeCharacter: string;
  passthrough: boolean;
  mirrored: boolean;
  warning?: string;
  transcriber?: string;
  cached?: Array<{ key: string; name: string; fileName: string; imageUrl: string }>;
}

class VoiceFaceApp {
  private video = $('webcam-video') as HTMLVideoElement;
  private canvas = $('render-canvas') as HTMLCanvasElement;
  private neuralStreamImg = $('neural-stream') as HTMLImageElement;
  private appShell = $('app');

  private localNeuralActive = false;
  private localPollTimer: number | null = null;

  private tracker = new FaceTracker();
  private stage: ThreeFaceStage;
  private landmarkSmoother = new LandmarkSmoother();
  private blendshapeSmoother = new BlendshapeSmoother();
  private voice: VoiceController;

  private apiConfig: ApiConfig = loadApiConfig();
  private settings: RenderSettings = loadRenderSettings();
  private activeCharacter: ActiveCharacter = { kind: 'preset', presetId: 'cyberpunk-samurai' };
  private cachedPortraits: PortraitRecord[] = [];

  private cameraStarted = false;
  private trackerReady = false;
  private isGenerating = false;
  private handsFreeEnabled = false;
  private toastTimer: number | null = null;

  // FPS & telemetry tracking
  private frameCounter = 0;
  private fpsWindowStart = performance.now();
  private currentFps = 0;
  private lastUiTelemetryUpdate = 0;

  // Persist latest tracked face across intermediate 60Hz/120Hz display refreshes
  // and brief 1-2 frame motion-blur dips during fast head turns.
  private lastLandmarks: Point3D[] | null = null;
  private lastBlendshapes: BlendshapeMap = {};
  private missedFaceFrames = 0;

  constructor() {
    this.stage = new ThreeFaceStage(this.canvas, this.settings);
    this.landmarkSmoother.setSmoothing(this.settings.smoothing);
    this.blendshapeSmoother.setSmoothing(this.settings.smoothing);

    this.voice = new VoiceController({
      onStateChange: (state, detail) => this.handleSpeechState(state, detail),
      onInterimTranscript: (text) => this.updateInterimCaption(text),
      onCommand: (cmd) => void this.executeCharacterQuery(cmd.characterQuery, cmd.isReset),
      onHandsFreeChange: (enabled) => {
        this.handsFreeEnabled = enabled;
        const btn = $('btn-handsfree');
        btn.textContent = `Hey Filter: ${enabled ? 'On' : 'Off'}`;
        btn.classList.toggle('active', enabled);
      },
      shouldPreferWhisperMic: () => {
        if (this.localNeuralActive) return true;
        const falKey = ($('fal-api-key') as HTMLInputElement).value.trim();
        return falKey.length > 10;
      },
      handleWhisperRecording: async (blob) => {
        if (this.localNeuralActive) {
          await this.sendVoiceToLocalNeural(blob);
          return;
        }
        const liveConfig = this.readLiveApiConfig();
        const text = await transcribeAudioWithFal(blob, liveConfig);
        if (!text) {
          this.showToast('Whisper heard silence — speak clearly closer to your mic.', true);
          return;
        }
        this.showToast(`Heard: "${text}"`);
        const parsed = parseVoiceCommand(text, false);
        if (parsed) {
          await this.executeCharacterQuery(parsed.characterQuery, parsed.isReset);
        }
      },
      transcribeAudioFallback: (blob) => {
        return transcribeAudioWithFal(blob, this.readLiveApiConfig());
      },
    });

    this.bindUi();
    this.renderPresetGrid();
    this.syncSettingsControls();
    this.syncApiControls();
    void this.refreshPortraitGallery();
    void this.initVoice();
    void this.probeLocalNeuralServer(true);

    // Respect ?clean=1 URL parameter for instant OBS Browser Source Clean Feed
    const params = new URLSearchParams(window.location.search);
    if (params.get('clean') === '1') {
      this.setCleanFeedMode(true);
    }

    // Check for preset query param e.g. ?preset=pirate-cat
    const initialPreset = params.get('preset') as PresetId | null;
    if (initialPreset && PRESETS.some((p) => p.id === initialPreset)) {
      this.selectPreset(initialPreset);
    } else {
      this.selectPreset('cyberpunk-samurai');
    }

    window.addEventListener('resize', () => this.stage.resize());
    this.startRenderLoop();
  }

  private async initVoice(): Promise<void> {
    const info = await this.voice.init();
    if (!info.supported) {
      const pttBtn = $('btn-ptt') as HTMLButtonElement;
      pttBtn.disabled = true;
      $('ptt-label').textContent = 'Voice N/A';
      ($('btn-handsfree') as HTMLButtonElement).disabled = true;
    } else if (info.localOnDevice) {
      this.showToast('On-device Web Speech API ready (private local transcription).');
    }
  }

  private bindUi(): void {
    // Start Camera
    $('btn-start-camera').addEventListener('click', () => void this.startCameraAndTracker());

    // Header Actions
    $('btn-engine-mode').addEventListener('click', () => {
      if (this.localNeuralActive) {
        this.disableLocalNeuralMode();
        this.showToast('Switched to Browser WebGL engine.');
      } else {
        void this.probeLocalNeuralServer(false);
      }
    });

    $('btn-mirror').addEventListener('click', () => {
      const nextMirrored = !this.settings.mirrored;
      this.updateSettings({ mirrored: nextMirrored });
      if (this.localNeuralActive) {
        void fetch(`${LOCAL_NEURAL_URL}/mirror`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mirrored: nextMirrored }),
        }).catch(() => {});
      }
    });

    $('btn-snapshot').addEventListener('click', () => this.takeSnapshot());
    $('btn-clean-feed').addEventListener('click', () => this.setCleanFeedMode(true));
    $('btn-exit-clean-feed').addEventListener('click', () => this.setCleanFeedMode(false));

    // Voice & Command Dock
    $('btn-ptt').addEventListener('click', () => this.voice.togglePushToTalk());
    $('btn-handsfree').addEventListener('click', () => {
      this.voice.setHandsFreeMode(!this.handsFreeEnabled);
    });

    const commandForm = $('command-form') as HTMLFormElement;
    const commandInput = $('command-input') as HTMLInputElement;
    commandForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const raw = commandInput.value.trim();
      if (!raw) return;
      const parsed = parseVoiceCommand(raw, false);
      commandInput.value = '';
      if (parsed) {
        void this.executeCharacterQuery(parsed.characterQuery, parsed.isReset);
      }
    });

    // Sidebar Tabs
    document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        if (!target) return;
        document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
        document.querySelectorAll('.tab-panel').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        $(`panel-${target}`).classList.add('active');
      });
    });

    // Upload Local Portrait
    const uploadInput = $('portrait-upload-input') as HTMLInputElement;
    uploadInput.addEventListener('change', () => {
      const file = uploadInput.files?.[0];
      uploadInput.value = '';
      if (file) {
        void this.handleLocalPortraitUpload(file);
      }
    });

    // AI Studio BYOK Controls (auto-save on every edit so pasted keys work immediately)
    const persistApiInputs = (showConfirmation = false) => {
      const provider = ($('api-provider') as HTMLSelectElement).value as ApiProvider;
      const falApiKey = ($('fal-api-key') as HTMLInputElement).value.trim();
      const proxyUrl = ($('proxy-url') as HTMLInputElement).value.trim();
      const proxyAuthToken = ($('proxy-token') as HTMLInputElement).value.trim();
      this.apiConfig = { provider, falApiKey, proxyUrl, proxyAuthToken };
      saveApiConfig(this.apiConfig);
      if (showConfirmation) {
        this.showToast('AI generator settings saved locally in your browser.');
      }
    };

    const providerSelect = $('api-provider') as HTMLSelectElement;
    providerSelect.addEventListener('change', () => {
      this.toggleProviderFields(providerSelect.value as ApiProvider);
      persistApiInputs(false);
    });

    for (const id of ['fal-api-key', 'proxy-url', 'proxy-token']) {
      $(id).addEventListener('input', () => persistApiInputs(false));
      $(id).addEventListener('change', () => persistApiInputs(false));
    }

    $('btn-save-api').addEventListener('click', () => persistApiInputs(true));

    document.querySelectorAll<HTMLButtonElement>('#quick-prompts .chip-btn').forEach((chip) => {
      chip.addEventListener('click', () => {
        const prompt = chip.dataset.prompt;
        if (prompt) {
          void this.executeCharacterQuery(prompt, false);
        }
      });
    });

    $('btn-clear-cache').addEventListener('click', () => void this.handleClearCache());

    // Tuning Sliders & Toggles
    const bindSlider = (
      id: string,
      valId: string,
      apply: (v: number) => void
    ) => {
      const input = $(id) as HTMLInputElement;
      input.addEventListener('input', () => {
        const num = Number(input.value);
        $(valId).textContent = `${Math.round(num * 100)}%`;
        apply(num);
      });
    };

    bindSlider('slider-opacity', 'val-opacity', (v) => this.updateSettings({ maskOpacity: v }));
    bindSlider('slider-feather', 'val-feather', (v) => this.updateSettings({ edgeFeather: v }));
    bindSlider('slider-smoothing', 'val-smoothing', (v) => {
      this.updateSettings({ smoothing: v });
      this.landmarkSmoother.setSmoothing(v);
      this.blendshapeSmoother.setSmoothing(v);
    });

    ($('toggle-eyes') as HTMLInputElement).addEventListener('change', (e) => {
      this.updateSettings({ cutoutEyes: (e.target as HTMLInputElement).checked });
    });
    ($('toggle-mouth') as HTMLInputElement).addEventListener('change', (e) => {
      this.updateSettings({ cutoutMouth: (e.target as HTMLInputElement).checked });
    });
    ($('toggle-wireframe') as HTMLInputElement).addEventListener('change', (e) => {
      this.updateSettings({ showWireframe: (e.target as HTMLInputElement).checked });
    });

    $('btn-recalibrate').addEventListener('click', () => {
      this.stage.recalibrateUvs();
      this.landmarkSmoother.reset();
      this.showToast('Face UV calibration reset — look straight ahead for a moment.');
    });

    // Global Keyboard Shortcuts (ignore when typing in an input)
    let spacePressedAt = 0;
    window.addEventListener('keydown', (e) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.code === 'Space' && !e.repeat) {
        e.preventDefault();
        if (!this.voice.getIsListening()) {
          spacePressedAt = performance.now();
          this.voice.startListening();
        } else {
          spacePressedAt = 0;
          this.voice.stopListening();
        }
      } else if (e.key === 'h' || e.key === 'H') {
        e.preventDefault();
        this.setCleanFeedMode(!this.settings.cleanFeedMode);
      } else if (e.key >= '1' && e.key <= '7') {
        const idx = Number(e.key) - 1;
        const preset = PRESETS[idx];
        if (preset) {
          this.selectPreset(preset.id);
          this.showToast(`Switched to ${preset.name}`);
        }
      }
    });

    // Support hold-Space-to-talk (release stops & commits spoken command)
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space' && spacePressedAt > 0) {
        const heldMs = performance.now() - spacePressedAt;
        spacePressedAt = 0;
        if (heldMs >= 350 && this.voice.getIsListening()) {
          this.voice.stopListening();
        }
      }
    });
  }

  private async startCameraAndTracker(): Promise<void> {
    const startBtn = $('btn-start-camera') as HTMLButtonElement;
    const titleEl = $('overlay-title');
    const descEl = $('overlay-desc');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      titleEl.textContent = 'Secure Context Required for Webcam';
      descEl.textContent =
        'navigator.mediaDevices is unavailable on insecure origins. Open this app via HTTPS (GitHub Pages) or http://localhost.';
      return;
    }

    startBtn.disabled = true;
    startBtn.textContent = 'Requesting Camera & Loading MediaPipe...';

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 60 },
          facingMode: 'user',
        },
        audio: false,
      });

      this.video.srcObject = stream;
      await this.video.play();
      this.stage.attachVideo(this.video);
      this.cameraStarted = true;

      if (!this.trackerReady) {
        startBtn.textContent = 'Loading MediaPipe Face Landmarker...';
        const info = await this.tracker.init();
        this.trackerReady = true;
        const gpuLabel = info.webGpuSupported ? 'WebGPU' : this.stage.getRendererBackend();
        $('stat-backend').textContent = `${info.delegate} · ${gpuLabel}`;
      }

      $('camera-overlay').classList.add('hidden');
      this.showToast('Webcam active! Press Space or click Push to Talk to switch characters.');
    } catch (err) {
      startBtn.disabled = false;
      startBtn.textContent = 'Retry Webcam & Face Engine';
      const msg = err instanceof Error ? err.message : String(err);
      titleEl.textContent = 'Could Not Start Webcam';
      descEl.textContent = `Check camera permissions and ensure no other app has exclusive access. (${msg})`;
      this.showToast(msg, true);
    }
  }

  private startRenderLoop(): void {
    const tick = (now: number) => {
      requestAnimationFrame(tick);
      if (this.localNeuralActive) return;

      if (this.cameraStarted && this.trackerReady) {
        const outcome = this.tracker.detectForVideo(this.video, now);
        if (outcome.status === 'updated') {
          const result = outcome.result;
          if (result.faceLandmarks && result.faceLandmarks.length > 0) {
            this.missedFaceFrames = 0;
            const rawLandmarks = result.faceLandmarks[0] as Point3D[];
            this.lastLandmarks = this.landmarkSmoother.filter(rawLandmarks, now);

            const categories = result.faceBlendshapes?.[0]?.categories;
            if (categories) {
              const rawShapes: BlendshapeMap = {};
              for (const c of categories) {
                rawShapes[c.categoryName] = c.score;
              }
              this.lastBlendshapes = this.blendshapeSmoother.filter(rawShapes, now);
            }
          } else {
            // Brief 3-frame hold prevents flashing bare face during rapid motion blur
            this.missedFaceFrames++;
            if (this.missedFaceFrames > 3) {
              this.lastLandmarks = null;
              this.lastBlendshapes = {};
              this.landmarkSmoother.reset();
              this.blendshapeSmoother.reset();
            }
          }
        }
      }

      this.stage.renderFrame(this.lastLandmarks, this.lastBlendshapes, this.video);

      // Update FPS and blendshape telemetry at ~12 Hz so DOM updates stay lightweight
      this.frameCounter++;
      if (now - this.fpsWindowStart >= 500) {
        this.currentFps = Math.round((this.frameCounter * 1000) / (now - this.fpsWindowStart));
        this.frameCounter = 0;
        this.fpsWindowStart = now;
        $('stat-fps').textContent = `${this.currentFps} FPS`;
      }

      if (now - this.lastUiTelemetryUpdate >= 80) {
        this.lastUiTelemetryUpdate = now;
        const faceEl = $('stat-face');
        if (!this.cameraStarted) {
          faceEl.textContent = 'Camera Off';
          faceEl.classList.remove('locked');
        } else if (this.lastLandmarks) {
          faceEl.textContent = 'Face Locked';
          faceEl.classList.add('locked');
        } else {
          faceEl.textContent = 'Searching Face...';
          faceEl.classList.remove('locked');
        }
        this.updateBlendshapeMeters(this.lastBlendshapes);
      }
    };

    requestAnimationFrame(tick);
  }

  private updateBlendshapeMeters(shapes: BlendshapeMap): void {
    const setBar = (id: string, val: number) => {
      const el = document.getElementById(id);
      if (el) el.style.width = `${Math.round(Math.min(1, Math.max(0, val)) * 100)}%`;
    };
    setBar('meter-jawOpen', shapes.jawOpen ?? 0);
    setBar('meter-eyeBlinkLeft', shapes.eyeBlinkLeft ?? 0);
    setBar('meter-eyeBlinkRight', shapes.eyeBlinkRight ?? 0);
    setBar(
      'meter-mouthSmile',
      ((shapes.mouthSmileLeft ?? 0) + (shapes.mouthSmileRight ?? 0)) / 2
    );
    setBar('meter-browInnerUp', shapes.browInnerUp ?? 0);
  }

  private renderPresetGrid(): void {
    const grid = $('preset-grid');
    grid.innerHTML = '';

    PRESETS.forEach((preset, index) => {
      const card = document.createElement('button');
      card.type = 'button';
      card.className = 'preset-card';
      card.dataset.presetId = preset.id;
      card.innerHTML = `
        <span class="preset-swatch" style="background:${preset.accentColor}"></span>
        <div class="preset-info">
          <div class="preset-name">
            <span>${index + 1}. ${preset.name}</span>
            <span class="preset-tag">${preset.badge}</span>
          </div>
          <div class="preset-desc">${preset.tagline}</div>
        </div>
      `;
      card.addEventListener('click', () => {
        this.selectPreset(preset.id);
        this.showToast(`Switched to ${preset.name}`);
      });
      grid.appendChild(card);
    });
  }

  private async refreshPortraitGallery(): Promise<void> {
    this.cachedPortraits = await listCachedPortraits();
    const grid = $('portrait-grid');
    $('cache-count-label').textContent = `${this.cachedPortraits.length} cached portrait${
      this.cachedPortraits.length === 1 ? '' : 's'
    }`;

    if (this.cachedPortraits.length === 0) {
      grid.innerHTML = `<div class="empty-state">No saved portraits yet. Say any novel character with a BYOK key or click <strong>+ Upload Portrait</strong> to test for free.</div>`;
      return;
    }

    grid.innerHTML = '';
    for (const record of this.cachedPortraits) {
      const card = document.createElement('div');
      card.className = 'portrait-card';
      if (this.activeCharacter.kind === 'portrait' && this.activeCharacter.record.key === record.key) {
        card.classList.add('active');
      }

      const img = document.createElement('img');
      img.src = record.imageDataUrl;
      img.alt = record.displayName;

      const meta = document.createElement('div');
      meta.className = 'portrait-card-meta';
      meta.textContent = record.displayName;

      const regenBtn = document.createElement('button');
      regenBtn.type = 'button';
      regenBtn.className = 'portrait-regen';
      regenBtn.title = 'Regenerate fresh photorealistic portrait';
      regenBtn.textContent = '↻';
      regenBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        void this.executeCharacterQuery(record.displayName, false, true);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'portrait-delete';
      delBtn.title = 'Remove from local cache';
      delBtn.textContent = '×';
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        void this.handleDeletePortrait(record.key);
      });

      card.append(img, meta, regenBtn, delBtn);
      card.addEventListener('click', () => {
        void this.applyPortraitRecord(record);
        this.showToast(`Loaded cached portrait: ${record.displayName} ($0)`);
      });
      grid.appendChild(card);
    }
  }

  private selectPreset(presetId: PresetId): void {
    if (this.localNeuralActive) {
      if (presetId === 'none') {
        void this.executeCharacterQuery('none', true);
      } else {
        const preset = PRESETS.find((p) => p.id === presetId);
        if (preset) {
          void this.executeCharacterQuery(preset.name, false);
        }
      }
      return;
    }

    this.activeCharacter = { kind: 'preset', presetId };
    const params = getPresetShaderParams(presetId);

    this.updateSettings({
      cutoutEyes: params.defaultCutoutEyes,
      cutoutMouth: params.defaultCutoutMouth,
    });
    this.stage.setPreset(presetId);

    const preset = PRESETS.find((p) => p.id === presetId);
    $('active-character-label').textContent = preset?.name ?? 'Original Camera';
    $('active-character-tag').textContent = presetId === 'none' ? 'PASSTHROUGH' : preset?.badge ?? 'PRESET';
    $('active-dot').style.background = preset?.accentColor ?? '#94a3b8';

    this.highlightActiveSelection();
  }

  private async applyPortraitRecord(record: PortraitRecord): Promise<void> {
    if (this.localNeuralActive) {
      try {
        await fetch(`${LOCAL_NEURAL_URL}/upload`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: record.displayName,
            imageDataUrl: record.imageDataUrl,
          }),
        });
        $('active-character-label').textContent = record.displayName;
        $('active-character-tag').textContent = 'NEURAL GPU';
        $('active-dot').style.background = '#22c55e';
      } catch (err) {
        this.showToast(`Local neural swap failed: ${err instanceof Error ? err.message : err}`, true);
      }
      return;
    }

    this.activeCharacter = { kind: 'portrait', record };
    this.updateSettings({
      cutoutEyes: false,
      cutoutMouth: false,
    });
    await this.stage.setPortraitCharacter(record);

    $('active-character-label').textContent = record.displayName;
    $('active-character-tag').textContent = record.sourceUvs ? 'ALIGNED AI' : 'PORTRAIT';
    $('active-dot').style.background = '#38bdf8';

    this.highlightActiveSelection();
  }

  private highlightActiveSelection(): void {
    document.querySelectorAll<HTMLElement>('.preset-card').forEach((card) => {
      const isMatch =
        this.activeCharacter.kind === 'preset' &&
        card.dataset.presetId === this.activeCharacter.presetId;
      card.classList.toggle('active', isMatch);
    });
    void this.refreshPortraitGallery();
  }

  private readLiveApiConfig(): ApiConfig {
    const liveConfig: ApiConfig = {
      provider: ($('api-provider') as HTMLSelectElement).value as ApiProvider,
      falApiKey: ($('fal-api-key') as HTMLInputElement).value.trim(),
      proxyUrl: ($('proxy-url') as HTMLInputElement).value.trim(),
      proxyAuthToken: ($('proxy-token') as HTMLInputElement).value.trim(),
    };
    this.apiConfig = liveConfig;
    saveApiConfig(liveConfig);
    return liveConfig;
  }

  private async probeLocalNeuralServer(silent: boolean): Promise<void> {
    try {
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 900);
      const res = await fetch(`${LOCAL_NEURAL_URL}/health`, { signal: controller.signal });
      window.clearTimeout(timeout);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const health = (await res.json()) as LocalHealthResponse;
      if (health.ok) {
        this.enableLocalNeuralMode(health);
        return;
      }
    } catch {
      if (!silent) {
        this.showToast(
          'Local Neural server not running on 127.0.0.1:8765. Start it with: cd local-gpu && python server.py',
          true
        );
      }
    }
  }

  private enableLocalNeuralMode(health: LocalHealthResponse): void {
    // Release browser webcam if currently active so Python has clean camera access
    if (this.video.srcObject) {
      const tracks = (this.video.srcObject as MediaStream).getTracks();
      tracks.forEach((t) => t.stop());
      this.video.srcObject = null;
      this.cameraStarted = false;
    }

    this.localNeuralActive = true;
    this.canvas.classList.add('hidden');
    this.neuralStreamImg.classList.remove('hidden');
    this.neuralStreamImg.src = `${LOCAL_NEURAL_URL}/stream?t=${Date.now()}`;
    $('camera-overlay').classList.add('hidden');

    const modeBtn = $('btn-engine-mode');
    modeBtn.textContent = 'Engine: Local Neural';
    modeBtn.classList.add('neural-active');

    this.syncLocalHealthUi(health);
    this.showToast(
      `Connected to Local Neural Engine (${health.engine})! Speak or type any character.`
    );

    if (this.localPollTimer !== null) {
      window.clearInterval(this.localPollTimer);
    }
    this.localPollTimer = window.setInterval(() => {
      void this.pollLocalHealth();
    }, 1200);
  }

  private disableLocalNeuralMode(): void {
    this.localNeuralActive = false;
    if (this.localPollTimer !== null) {
      window.clearInterval(this.localPollTimer);
      this.localPollTimer = null;
    }
    this.neuralStreamImg.src = '';
    this.neuralStreamImg.classList.add('hidden');
    this.canvas.classList.remove('hidden');

    const modeBtn = $('btn-engine-mode');
    modeBtn.textContent = 'Engine: Browser';
    modeBtn.classList.remove('neural-active');

    if (!this.cameraStarted) {
      $('camera-overlay').classList.remove('hidden');
    }
  }

  private async pollLocalHealth(): Promise<void> {
    if (!this.localNeuralActive) return;
    try {
      const res = await fetch(`${LOCAL_NEURAL_URL}/health`);
      if (!res.ok) throw new Error();
      const health = (await res.json()) as LocalHealthResponse;
      this.syncLocalHealthUi(health);
    } catch {
      this.disableLocalNeuralMode();
      this.showToast('Local Neural server disconnected — switched back to Browser mode.', true);
    }
  }

  private syncLocalHealthUi(health: LocalHealthResponse): void {
    $('stat-fps').textContent = `${health.fps.toFixed(1)} FPS`;
    $('stat-backend').textContent = `Neural · ${health.engine}`;
    const faceEl = $('stat-face');
    faceEl.textContent = health.warning ? 'Check Camera' : 'Neural Live';
    faceEl.classList.toggle('locked', !health.warning);

    $('active-character-label').textContent = health.activeCharacter;
    $('active-character-tag').textContent = health.passthrough ? 'PASSTHROUGH' : 'NEURAL GPU';
    $('active-dot').style.background = health.passthrough ? '#94a3b8' : '#22c55e';
  }

  private async sendVoiceToLocalNeural(blob: Blob): Promise<void> {
    const liveConfig = this.readLiveApiConfig();
    this.showToast('Transcribing voice & updating neural face...');
    $('active-dot').classList.add('generating');
    try {
      const headers: Record<string, string> = {
        'Content-Type': blob.type || 'audio/webm',
      };
      if (liveConfig.falApiKey) {
        headers['X-Fal-Key'] = liveConfig.falApiKey;
      }
      const res = await fetch(`${LOCAL_NEURAL_URL}/voice`, {
        method: 'POST',
        headers,
        body: blob,
      });
      const data = (await res.json()) as {
        ok?: boolean;
        transcript?: string;
        character?: string;
        fromCache?: boolean;
        error?: string;
      };
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `Local server HTTP ${res.status}`);
      }
      if (!data.transcript) {
        this.showToast('Heard silence — speak closer to your mic.', true);
        return;
      }
      const tag = data.fromCache ? 'cached $0' : 'FLUX.1 schnell';
      this.showToast(`Heard "${data.transcript}" → ${data.character} (${tag})`);
      void this.pollLocalHealth();
    } finally {
      $('active-dot').classList.remove('generating');
    }
  }

  /**
   * Decoupled async voice/text command router:
   * - In Local Neural mode: sends directly to http://127.0.0.1:8765/character
   * - In Browser WebGL mode: preset -> IndexedDB cache -> FLUX.1 [schnell]
   */
  private async executeCharacterQuery(
    query: string,
    isReset: boolean,
    forceRegenerate = false
  ): Promise<void> {
    if (this.localNeuralActive) {
      const liveConfig = this.readLiveApiConfig();
      this.isGenerating = true;
      $('active-dot').classList.add('generating');
      this.showToast(
        isReset ? 'Resetting to original camera...' : `Transforming into "${query}" on Local Neural engine...`
      );
      try {
        const res = await fetch(`${LOCAL_NEURAL_URL}/character`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query,
            reset: isReset,
            forceRegenerate,
            falKey: liveConfig.falApiKey,
          }),
        });
        const data = (await res.json()) as {
          ok?: boolean;
          character?: string;
          fromCache?: boolean;
          error?: string;
        };
        if (!res.ok || !data.ok) {
          throw new Error(data.error || `Local neural server HTTP ${res.status}`);
        }
        const tag = isReset ? 'passthrough' : data.fromCache ? 'cached $0' : 'FLUX.1 schnell';
        this.showToast(`Live Neural: ${data.character} (${tag})`);
        void this.pollLocalHealth();
      } catch (err) {
        this.showToast(err instanceof Error ? err.message : 'Local neural switch failed', true);
      } finally {
        this.isGenerating = false;
        $('active-dot').classList.remove('generating');
      }
      return;
    }

    if (isReset) {
      this.selectPreset('none');
      this.showToast('Filter cleared — back to original camera.');
      return;
    }

    if (!forceRegenerate) {
      const matchedPreset = matchPresetByQuery(query);
      if (matchedPreset) {
        this.selectPreset(matchedPreset.id);
        this.showToast(`Switched to preset: ${matchedPreset.name}`);
        return;
      }

      // Check IndexedDB cache first ($0 instant switch)
      const cached = await getCachedPortrait(query);
      if (cached) {
        await this.applyPortraitRecord(cached);
        this.showToast(`Instant cache hit: ${cached.displayName} ($0)`);
        return;
      }
    }

    // Cache miss -> call AI generator asynchronously while webcam keeps running smoothly
    if (this.isGenerating) {
      this.showToast('Already generating a portrait — please wait a second...');
      return;
    }

    this.isGenerating = true;
    $('active-dot').classList.add('generating');
    this.showToast(`Generating "${query}" portrait via FLUX.1 [schnell]...`);

    const liveConfig = this.readLiveApiConfig();

    try {
      const record = await generateCharacterPortrait(query, liveConfig, (img) =>
        this.tracker.extractPortraitUvs(img)
      );
      await saveCachedPortrait(record);
      await this.applyPortraitRecord(record);
      await this.refreshPortraitGallery();
      const alignNote = record.sourceUvs
        ? 'landmarks aligned pixel-for-pixel'
        : 'canonical UV projection';
      this.showToast(`Transformed into ${record.displayName} (${alignNote})!`);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Character generation failed';
      this.showToast(message, true);
      // Open AI Studio tab if user hasn't configured a key yet
      if (message.includes('API key') || message.includes('proxy URL')) {
        document.querySelector<HTMLButtonElement>('.tab-btn[data-tab="ai"]')?.click();
      }
    } finally {
      this.isGenerating = false;
      $('active-dot').classList.remove('generating');
    }
  }

  private async handleLocalPortraitUpload(file: File): Promise<void> {
    this.showToast(`Aligning "${file.name}" to your 3D face mesh...`);
    try {
      const record = await importLocalPortraitFile(file, (img) =>
        this.tracker.extractPortraitUvs(img)
      );
      await saveCachedPortrait(record);
      await this.applyPortraitRecord(record);
      await this.refreshPortraitGallery();
      this.showToast(
        record.sourceUvs
          ? `Loaded "${record.displayName}" with exact facial landmark UV alignment!`
          : `Loaded "${record.displayName}" with canonical face UV mapping.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Could not import portrait';
      this.showToast(msg, true);
    }
  }

  private async handleDeletePortrait(key: string): Promise<void> {
    await deleteCachedPortrait(key);
    if (this.activeCharacter.kind === 'portrait' && this.activeCharacter.record.key === key) {
      this.selectPreset('cyberpunk-samurai');
    }
    await this.refreshPortraitGallery();
    this.showToast('Removed portrait from local cache.');
  }

  private async handleClearCache(): Promise<void> {
    await clearPortraitCache();
    if (this.activeCharacter.kind === 'portrait') {
      this.selectPreset('cyberpunk-samurai');
    }
    await this.refreshPortraitGallery();
    this.showToast('Cleared all cached portraits.');
  }

  private updateSettings(patch: Partial<RenderSettings>): void {
    this.settings = { ...this.settings, ...patch };
    this.stage.updateSettings(this.settings);
    saveRenderSettings(this.settings);
    this.syncSettingsControls();
  }

  private syncSettingsControls(): void {
    $('btn-mirror').textContent = `Mirror: ${this.settings.mirrored ? 'On' : 'Off'}`;
    ($('slider-opacity') as HTMLInputElement).value = String(this.settings.maskOpacity);
    $('val-opacity').textContent = `${Math.round(this.settings.maskOpacity * 100)}%`;

    ($('slider-feather') as HTMLInputElement).value = String(this.settings.edgeFeather);
    $('val-feather').textContent = `${Math.round(this.settings.edgeFeather * 100)}%`;

    ($('slider-smoothing') as HTMLInputElement).value = String(this.settings.smoothing);
    $('val-smoothing').textContent = `${Math.round(this.settings.smoothing * 100)}%`;

    ($('toggle-eyes') as HTMLInputElement).checked = this.settings.cutoutEyes;
    ($('toggle-mouth') as HTMLInputElement).checked = this.settings.cutoutMouth;
    ($('toggle-wireframe') as HTMLInputElement).checked = this.settings.showWireframe;
  }

  private syncApiControls(): void {
    ($('api-provider') as HTMLSelectElement).value = this.apiConfig.provider;
    ($('fal-api-key') as HTMLInputElement).value = this.apiConfig.falApiKey;
    ($('proxy-url') as HTMLInputElement).value = this.apiConfig.proxyUrl;
    ($('proxy-token') as HTMLInputElement).value = this.apiConfig.proxyAuthToken;
    this.toggleProviderFields(this.apiConfig.provider);
  }

  private toggleProviderFields(provider: ApiProvider): void {
    $('fal-config-fields').classList.toggle('hidden', provider !== 'fal');
    $('proxy-config-fields').classList.toggle('hidden', provider !== 'proxy');
  }

  private setCleanFeedMode(enabled: boolean): void {
    this.settings.cleanFeedMode = enabled;
    this.appShell.classList.toggle('clean-feed', enabled);
    $('btn-exit-clean-feed').classList.toggle('hidden', !enabled);
    // Allow layout pass to settle then resize WebGL viewport to full window
    requestAnimationFrame(() => this.stage.resize());
  }

  private takeSnapshot(): void {
    const dataUrl = this.stage.captureSnapshotDataUrl();
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = `voiceface-${Date.now()}.png`;
    link.click();
    this.showToast('Snapshot saved as PNG.');
  }

  private handleSpeechState(state: string, detail?: string): void {
    const pttBtn = $('btn-ptt');
    const pttLabel = $('ptt-label');

    if (state === 'listening') {
      pttBtn.classList.add('listening');
      pttLabel.textContent = 'Listening...';
    } else if (state === 'processing') {
      pttBtn.classList.remove('listening');
      pttLabel.textContent = 'Transcribing...';
    } else {
      pttBtn.classList.remove('listening');
      pttLabel.textContent = 'Push to Talk';
    }

    if (detail) {
      this.showToast(detail, state === 'error');
    }
  }

  private updateInterimCaption(text: string): void {
    const el = $('interim-caption');
    if (text) {
      el.textContent = `"${text}"`;
      el.classList.remove('hidden');
    } else {
      el.textContent = '';
      el.classList.add('hidden');
    }
  }

  private showToast(message: string, isError = false): void {
    const el = $('status-toast');
    el.textContent = message;
    el.classList.toggle('error', isError);
    el.classList.remove('hidden');

    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
    }
    this.toastTimer = window.setTimeout(() => {
      el.classList.add('hidden');
    }, isError ? 8500 : 4500);
  }
}

new VoiceFaceApp();
