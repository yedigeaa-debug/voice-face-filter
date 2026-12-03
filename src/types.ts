export type ApiProvider = 'fal' | 'proxy';

export interface ApiConfig {
  provider: ApiProvider;
  falApiKey: string;
  proxyUrl: string;
  proxyAuthToken: string;
}

export interface RenderSettings {
  mirrored: boolean;
  maskOpacity: number;
  edgeFeather: number;
  smoothing: number; // 0 (raw) to 1 (very smooth)
  cutoutEyes: boolean;
  cutoutMouth: boolean;
  showWireframe: boolean;
  cleanFeedMode: boolean;
}

export type PresetId =
  | 'none'
  | 'cyberpunk-samurai'
  | 'pirate-cat'
  | 'ice-wizard'
  | 'golden-pharaoh'
  | 'neon-kitsune'
  | 'retro-hologram';

export interface PresetDefinition {
  id: PresetId;
  name: string;
  tagline: string;
  keywords: string[];
  accentColor: string;
  badge: string;
}

export interface PortraitRecord {
  id: string;
  key: string; // normalized character name
  displayName: string;
  prompt: string;
  imageDataUrl: string; // stored as data URL (or blob) in IndexedDB
  sourceUvs: number[] | null; // 468 * 2 UV pairs if face detected in portrait
  createdAt: number;
  source: 'ai' | 'upload';
}

export type ActiveCharacter =
  | { kind: 'preset'; presetId: PresetId }
  | { kind: 'portrait'; record: PortraitRecord };

export type BlendshapeMap = Record<string, number>;

export interface EngineStats {
  fps: number;
  inferenceMs: number;
  faceDetected: boolean;
  delegate: 'GPU' | 'CPU';
  webGpuSupported: boolean;
  rendererBackend: 'WebGL2' | 'WebGL';
}

export type SpeechState = 'idle' | 'listening' | 'processing' | 'unsupported' | 'error';

export interface VoiceCommandResult {
  rawTranscript: string;
  characterQuery: string;
  isReset: boolean;
}
