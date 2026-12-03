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
  processLocally?: boolean;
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
  available?: (opts: { langs: string[]; processLocally?: boolean }) => Promise<string>;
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
}

export class VoiceController {
  private recognition: SpeechRecognitionLike | null = null;
  private SpeechCtor: SpeechRecognitionConstructor | null = null;
  private callbacks: VoiceControllerCallbacks;
  private handsFreeMode = false;
  private isListening = false;
  private localProcessingAvailable = false;

  constructor(callbacks: VoiceControllerCallbacks) {
    this.callbacks = callbacks;
    const win = window as unknown as {
      SpeechRecognition?: SpeechRecognitionConstructor;
      webkitSpeechRecognition?: SpeechRecognitionConstructor;
    };
    this.SpeechCtor = win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
  }

  async init(): Promise<{ supported: boolean; localOnDevice: boolean }> {
    if (!this.SpeechCtor) {
      this.callbacks.onStateChange(
        'unsupported',
        'Web Speech API unavailable in this browser — use the text command bar.'
      );
      return { supported: false, localOnDevice: false };
    }

    // Safely check on-device speech recognition (Chrome 139+ / Edge 139+)
    if (typeof this.SpeechCtor.available === 'function') {
      try {
        const status = await this.SpeechCtor.available({
          langs: ['en-US'],
          processLocally: true,
        });
        this.localProcessingAvailable = status === 'available';
      } catch {
        this.localProcessingAvailable = false;
      }
    }

    this.callbacks.onStateChange('idle');
    return { supported: true, localOnDevice: this.localProcessingAvailable };
  }

  isSupported(): boolean {
    return this.SpeechCtor !== null;
  }

  isLocalOnDevice(): boolean {
    return this.localProcessingAvailable;
  }

  setHandsFreeMode(enabled: boolean): void {
    this.handsFreeMode = enabled;
    if (enabled) {
      this.startListening();
    } else if (this.isListening) {
      this.stopListening();
    }
  }

  startListening(): void {
    if (!this.SpeechCtor) {
      this.callbacks.onStateChange('unsupported', 'Use the command input below');
      return;
    }
    if (this.isListening) return;

    const rec = new this.SpeechCtor();
    rec.lang = 'en-US';
    rec.continuous = this.handsFreeMode;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    if (this.localProcessingAvailable) {
      try {
        rec.processLocally = true;
      } catch {
        // Ignore if browser rejects local mode assignment
      }
    }

    rec.onstart = () => {
      this.isListening = true;
      this.callbacks.onStateChange(
        'listening',
        this.handsFreeMode ? 'Say "Hey Filter, turn me into..."' : 'Listening... speak a character'
      );
    };

    rec.onresult = (event: SpeechRecognitionEventLike) => {
      let interim = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript ?? '';
        if (res.isFinal) {
          this.callbacks.onInterimTranscript('');
          const cmd = parseVoiceCommand(transcript, this.handsFreeMode);
          if (cmd) {
            this.callbacks.onCommand(cmd);
          } else if (!this.handsFreeMode && transcript.trim()) {
            this.callbacks.onStateChange('idle', `Heard "${transcript.trim()}"`);
          }
        } else {
          interim += transcript;
        }
      }
      if (interim) {
        this.callbacks.onInterimTranscript(interim.trim());
      }
    };

    rec.onerror = (event: SpeechRecognitionErrorEventLike) => {
      this.isListening = false;
      if (event.error === 'no-speech' || event.error === 'aborted') {
        this.callbacks.onStateChange('idle');
        return;
      }
      const message =
        event.error === 'not-allowed'
          ? 'Microphone permission blocked — allow mic access in browser settings.'
          : `Voice error: ${event.error}`;
      this.callbacks.onStateChange('error', message);
    };

    rec.onend = () => {
      this.isListening = false;
      this.callbacks.onInterimTranscript('');
      if (this.handsFreeMode) {
        // Keep wake-word listener alive cleanly
        window.setTimeout(() => {
          if (this.handsFreeMode && !this.isListening) {
            this.startListening();
          }
        }, 350);
      } else {
        this.callbacks.onStateChange('idle');
      }
    };

    this.recognition = rec;
    try {
      rec.start();
    } catch {
      this.isListening = false;
      this.callbacks.onStateChange('idle');
    }
  }

  stopListening(): void {
    this.handsFreeMode = false;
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
      this.handsFreeMode = false;
      this.startListening();
    }
  }

  dispose(): void {
    this.handsFreeMode = false;
    try {
      this.recognition?.abort();
    } catch {
      // ignore
    }
    this.recognition = null;
  }
}
