import type { SpeechState, VoiceCommandResult } from '../types';

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence: number;
}

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: SpeechRecognitionResultLike;
  };
}

interface SpeechRecognitionErrorEventLike {
  error: string;
  message?: string;
}

interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

interface SpeechRecognitionConstructor {
  new (): SpeechRecognitionLike;
}

const TRIGGER_REGEX =
  /(?:turn me into|transform me into|change me into|make me into|make me|switch to|switch me to|become|be)\s+(?:a\s+|an\s+|the\s+)?(.+)/i;

const WAKE_WORD_REGEX = /^(?:hey\s+filter|ok\s+filter|filter)[,\s]+(.+)/i;

const RESET_PHRASES = new Set([
  'reset',
  'off',
  'none',
  'normal',
  'original',
  'clear',
  'clear filter',
  'remove filter',
  'turn off',
  'turn off filter',
  'stop filter',
  'back to normal',
  'back to me',
  'no filter',
]);

/**
 * Extracts a clean character prompt or reset command from raw speech or text.
 */
export function parseVoiceCommand(
  rawTranscript: string,
  requireWakeWord = false
): VoiceCommandResult | null {
  let cleaned = rawTranscript
    .trim()
    .replace(/[.!?]+$/g, '')
    .replace(/^(?:uh+|um+|like|so|please)\s+/i, '')
    .trim();

  if (!cleaned) return null;

  if (requireWakeWord) {
    const wakeMatch = cleaned.match(WAKE_WORD_REGEX);
    if (!wakeMatch) return null;
    cleaned = wakeMatch[1].trim();
  } else {
    // Strip optional wake word even in Push-to-Talk mode
    const wakeMatch = cleaned.match(WAKE_WORD_REGEX);
    if (wakeMatch) {
      cleaned = wakeMatch[1].trim();
    }
  }

  const lower = cleaned.toLowerCase();
  if (RESET_PHRASES.has(lower)) {
    return {
      rawTranscript,
      characterQuery: 'none',
      isReset: true,
    };
  }

  const triggerMatch = cleaned.match(TRIGGER_REGEX);
  let characterQuery = (triggerMatch ? triggerMatch[1] : cleaned).trim();
  characterQuery = characterQuery
    .replace(/^(?:a|an|the)\s+/i, '')
    .replace(/\s+(?:please|now)$/i, '')
    .trim();

  if (!characterQuery) return null;

  if (RESET_PHRASES.has(characterQuery.toLowerCase())) {
    return {
      rawTranscript,
      characterQuery: 'none',
      isReset: true,
    };
  }

  return {
    rawTranscript,
    characterQuery,
    isReset: false,
  };
}

export interface VoiceControllerCallbacks {
  onStateChange: (state: SpeechState, detail?: string) => void;
  onInterimTranscript: (text: string) => void;
  onCommand: (command: VoiceCommandResult) => void;
  onHandsFreeChange?: (enabled: boolean) => void;
  shouldPreferWhisperMic?: () => boolean;
  handleWhisperRecording?: (audioBlob: Blob) => Promise<void>;
  transcribeAudioFallback?: (audioBlob: Blob) => Promise<string>;
}

export class VoiceController {
  private recognition: SpeechRecognitionLike | null = null;
  private SpeechCtor: SpeechRecognitionConstructor | null = null;
  private callbacks: VoiceControllerCallbacks;
  private handsFreeMode = false;
  private isListening = false;
  private lastTranscript = '';
  private firedCommandThisSession = false;

  // Fallback MediaRecorder + fal.ai Whisper engine when Web Speech API is unavailable
  // or blocked (common in Brave, Arc, Firefox, or macOS without Google speech access).
  private useWhisperFallback = false;
  private mediaRecorder: MediaRecorder | null = null;
  private micStream: MediaStream | null = null;
  private recordedChunks: Blob[] = [];
  private autoStopTimer: number | null = null;
  private levelRaf: number | null = null;
  private audioCtx: AudioContext | null = null;

  constructor(callbacks: VoiceControllerCallbacks) {
    this.callbacks = callbacks;
    const win = window as unknown as {
      SpeechRecognition?: SpeechRecognitionConstructor;
      webkitSpeechRecognition?: SpeechRecognitionConstructor;
    };
    this.SpeechCtor = win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
  }

  async init(): Promise<{ supported: boolean; localOnDevice: boolean }> {
    const hasMicRecorder =
      typeof navigator !== 'undefined' &&
      Boolean(navigator.mediaDevices?.getUserMedia) &&
      typeof MediaRecorder !== 'undefined';

    if (!this.SpeechCtor && hasMicRecorder && this.callbacks.transcribeAudioFallback) {
      this.useWhisperFallback = true;
      this.callbacks.onStateChange('idle');
      return { supported: true, localOnDevice: false };
    }

    if (!this.SpeechCtor) {
      this.callbacks.onStateChange(
        'unsupported',
        'Web Speech API unavailable in this browser — use the text command bar.'
      );
      return { supported: false, localOnDevice: false };
    }

    this.callbacks.onStateChange('idle');
    return { supported: true, localOnDevice: false };
  }

  isSupported(): boolean {
    return this.SpeechCtor !== null || this.useWhisperFallback;
  }

  getIsListening(): boolean {
    return this.isListening;
  }

  private disableHandsFree(): void {
    if (this.handsFreeMode) {
      this.handsFreeMode = false;
      this.callbacks.onHandsFreeChange?.(false);
    }
  }

  setHandsFreeMode(enabled: boolean): void {
    if (enabled && this.useWhisperFallback) {
      this.disableHandsFree();
      this.callbacks.onStateChange(
        'error',
        'Browser continuous speech is unavailable here — use Push to Talk (Space) with Whisper Mic.'
      );
      return;
    }

    this.handsFreeMode = enabled;
    this.callbacks.onHandsFreeChange?.(enabled);
    if (enabled) {
      this.startListening();
    } else if (this.isListening) {
      this.stopListening();
    }
  }

  private dispatchTranscript(transcript: string): void {
    const trimmed = transcript.trim();
    if (!trimmed) return;

    const cmd = parseVoiceCommand(trimmed, this.handsFreeMode);
    if (cmd) {
      this.firedCommandThisSession = true;
      this.lastTranscript = '';
      this.callbacks.onCommand(cmd);
    } else if (this.handsFreeMode) {
      this.callbacks.onStateChange(
        'listening',
        `Heard "${trimmed}" — say "Hey Filter, ${trimmed}" or click Push to Talk.`
      );
    } else {
      this.callbacks.onStateChange('idle', `Heard "${trimmed}"`);
    }
  }

  startListening(): void {
    if (this.isListening) return;

    const preferWhisper = Boolean(
      !this.handsFreeMode && this.callbacks.shouldPreferWhisperMic?.()
    );

    if (preferWhisper || this.useWhisperFallback || !this.SpeechCtor) {
      void this.startWhisperRecording();
      return;
    }

    const rec = new this.SpeechCtor();
    rec.lang = 'en-US';
    rec.continuous = this.handsFreeMode;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    this.lastTranscript = '';
    this.firedCommandThisSession = false;

    rec.onstart = () => {
      this.isListening = true;
      this.callbacks.onStateChange(
        'listening',
        this.handsFreeMode
          ? 'Hands-free active — say "Hey Filter, turn me into..."'
          : 'Listening... speak a character name'
      );
    };

    rec.onresult = (event: SpeechRecognitionEventLike) => {
      let fullInterim = '';
      let finalChunk = '';

      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript ?? '';
        if (res.isFinal) {
          finalChunk += ` ${transcript}`;
        } else {
          fullInterim += transcript;
        }
      }

      if (finalChunk.trim()) {
        this.callbacks.onInterimTranscript('');
        this.dispatchTranscript(finalChunk);
        if (!this.handsFreeMode) {
          try {
            rec.stop();
          } catch {
            // ignore
          }
        }
      } else if (fullInterim.trim()) {
        this.lastTranscript = fullInterim.trim();
        this.callbacks.onInterimTranscript(this.lastTranscript);
      }
    };

    rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
      this.isListening = false;
      if (event.error === 'aborted') {
        this.callbacks.onStateChange('idle');
        return;
      }

      // If browser Web Speech service is blocked (e.g. Brave/Arc/network error),
      // switch automatically to MediaRecorder + fal.ai Whisper!
      if (
        (event.error === 'network' || event.error === 'service-not-allowed') &&
        this.callbacks.transcribeAudioFallback
      ) {
        const wasHandsFree = this.handsFreeMode;
        this.disableHandsFree();
        this.useWhisperFallback = true;
        if (wasHandsFree) {
          this.callbacks.onStateChange(
            'error',
            'Browser speech service unavailable — switched Push to Talk to fal.ai Whisper Mic. Click Push to Talk (or Space), speak, then click Stop.'
          );
        } else {
          // Immediately start Whisper recording for this Push-to-Talk press!
          void this.startWhisperRecording();
        }
        return;
      }

      if (event.error === 'no-speech') {
        if (!this.handsFreeMode) {
          this.callbacks.onStateChange(
            'error',
            'No speech heard — check mic permission or click Push to Talk again.'
          );
        } else {
          this.callbacks.onStateChange('idle');
        }
        return;
      }

      if (event.error === 'not-allowed') {
        this.disableHandsFree();
      }

      const message =
        event.error === 'not-allowed'
          ? 'Microphone permission blocked — allow mic access in browser & macOS System Settings.'
          : `Voice error: ${event.error}`;
      this.callbacks.onStateChange('error', message);
    };

    rec.onend = () => {
      this.isListening = false;
      this.callbacks.onInterimTranscript('');

      if (!this.firedCommandThisSession && this.lastTranscript.trim()) {
        const pending = this.lastTranscript;
        this.lastTranscript = '';
        this.dispatchTranscript(pending);
      }

      if (this.handsFreeMode) {
        window.setTimeout(() => {
          if (this.handsFreeMode && !this.isListening) {
            this.startListening();
          }
        }, 400);
      } else {
        this.callbacks.onStateChange('idle');
      }
    };

    this.recognition = rec;
    try {
      rec.start();
    } catch (err) {
      this.isListening = false;
      this.disableHandsFree();
      const msg = err instanceof Error ? err.message : 'Could not start speech recognition';
      this.callbacks.onStateChange('error', msg);
    }
  }

  private async startWhisperRecording(): Promise<void> {
    if (!this.callbacks.handleWhisperRecording && !this.callbacks.transcribeAudioFallback) {
      this.callbacks.onStateChange('unsupported', 'Use the text command bar below.');
      return;
    }

    try {
      this.micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/mp4')
          ? 'audio/mp4'
          : '';

      const recorder = mimeType
        ? new MediaRecorder(this.micStream, { mimeType })
        : new MediaRecorder(this.micStream);

      this.recordedChunks = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          this.recordedChunks.push(ev.data);
        }
      };

      recorder.onstop = () => {
        this.cleanupMicStream();
        const chunks = this.recordedChunks;
        this.recordedChunks = [];
        this.isListening = false;
        this.callbacks.onInterimTranscript('');

        if (chunks.length === 0) {
          this.callbacks.onStateChange('idle');
          return;
        }

        const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
        this.callbacks.onStateChange('processing', 'Transcribing voice via Whisper...');

        if (this.callbacks.handleWhisperRecording) {
          void this.callbacks
            .handleWhisperRecording(blob)
            .then(() => {
              this.callbacks.onStateChange('idle');
            })
            .catch((err) => {
              const msg = err instanceof Error ? err.message : 'Voice command failed';
              this.callbacks.onStateChange('error', msg);
            });
          return;
        }

        void this.callbacks
          .transcribeAudioFallback!(blob)
          .then((text) => {
            this.callbacks.onStateChange('idle');
            if (!text) {
              this.callbacks.onStateChange('error', 'Whisper heard silence — speak clearly closer to your mic.');
              return;
            }
            this.dispatchTranscript(text);
          })
          .catch((err) => {
            const msg = err instanceof Error ? err.message : 'Voice transcription failed';
            this.callbacks.onStateChange('error', msg);
          });
      };

      this.mediaRecorder = recorder;
      this.isListening = true;
      recorder.start();

      // Live WebAudio level bar so the user sees mic input moving in real time
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) {
          this.audioCtx = new AudioCtx();
          const source = this.audioCtx.createMediaStreamSource(this.micStream);
          const analyser = this.audioCtx.createAnalyser();
          analyser.fftSize = 256;
          source.connect(analyser);
          const data = new Uint8Array(analyser.frequencyBinCount);
          const updateMeter = () => {
            if (!this.isListening) return;
            analyser.getByteTimeDomainData(data);
            let sum = 0;
            for (let i = 0; i < data.length; i++) {
              const v = (data[i] - 128) / 128;
              sum += v * v;
            }
            const rms = Math.sqrt(sum / data.length);
            const bars = Math.min(8, Math.max(1, Math.round(rms * 38)));
            const meter = '█'.repeat(bars) + '░'.repeat(8 - bars);
            this.callbacks.onInterimTranscript(`🎤 [${meter}] Speak now — click Listening to send`);
            this.levelRaf = requestAnimationFrame(updateMeter);
          };
          this.levelRaf = requestAnimationFrame(updateMeter);
        }
      } catch {
        this.callbacks.onInterimTranscript('🎤 Recording voice... click Listening to send');
      }

      this.callbacks.onStateChange(
        'listening',
        'Recording (Whisper Mic)... speak now, then click Listening (or release Space)'
      );

      // Safety auto-stop at 6 seconds so clips stay fast
      this.autoStopTimer = window.setTimeout(() => {
        if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
          this.stopListening();
        }
      }, 6000);
    } catch (err) {
      this.isListening = false;
      this.cleanupMicStream();
      const msg = err instanceof Error ? err.message : 'Microphone access denied';
      this.callbacks.onStateChange('error', `Mic error: ${msg}`);
    }
  }

  private cleanupMicStream(): void {
    if (this.levelRaf !== null) {
      cancelAnimationFrame(this.levelRaf);
      this.levelRaf = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    if (this.autoStopTimer !== null) {
      window.clearTimeout(this.autoStopTimer);
      this.autoStopTimer = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
  }

  stopListening(): void {
    this.disableHandsFree();

    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      try {
        this.mediaRecorder.stop();
      } catch {
        this.cleanupMicStream();
      }
      this.isListening = false;
      return;
    }

    if (this.recognition && this.isListening) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
    }
    this.isListening = false;
  }

  togglePushToTalk(): void {
    if (this.isListening) {
      this.stopListening();
    } else {
      this.disableHandsFree();
      this.startListening();
    }
  }

  dispose(): void {
    this.disableHandsFree();
    this.cleanupMicStream();
    try {
      this.recognition?.abort();
    } catch {
      // ignore
    }
    this.recognition = null;
  }
}
