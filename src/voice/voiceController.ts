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
}

export class VoiceController {
  private recognition: SpeechRecognitionLike | null = null;
  private SpeechCtor: SpeechRecognitionConstructor | null = null;
  private callbacks: VoiceControllerCallbacks;
  private handsFreeMode = false;
  private isListening = false;
  private lastTranscript = '';
  private firedCommandThisSession = false;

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

    this.callbacks.onStateChange('idle');
    return { supported: true, localOnDevice: false };
  }

  isSupported(): boolean {
    return this.SpeechCtor !== null;
  }

  getIsListening(): boolean {
    return this.isListening;
  }

  setHandsFreeMode(enabled: boolean): void {
    this.handsFreeMode = enabled;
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
        `Heard "${trimmed}" — start with "Hey Filter, ..." or use Push to Talk.`
      );
    } else {
      this.callbacks.onStateChange('idle', `Heard "${trimmed}"`);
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
        // In Push-to-Talk mode, stop immediately once we have a final command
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
      if (event.error === 'no-speech') {
        if (!this.handsFreeMode) {
          this.callbacks.onStateChange(
            'error',
            'No speech heard — check browser mic permissions or type in the bar below.'
          );
        } else {
          this.callbacks.onStateChange('idle');
        }
        return;
      }
      const message =
        event.error === 'not-allowed' || event.error === 'service-not-allowed'
          ? 'Microphone permission blocked — allow mic access in browser/macOS settings.'
          : event.error === 'network'
            ? 'Browser speech service network error — try Chrome/Safari or type in the bar below.'
            : `Voice error: ${event.error}`;
      this.callbacks.onStateChange('error', message);
    };

    rec.onend = () => {
      this.isListening = false;
      this.callbacks.onInterimTranscript('');

      // Important for macOS Chrome/Safari: if recognition stops before emitting isFinal,
      // still execute the last heard interim transcript so speech never gets dropped!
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
        }, 350);
      } else {
        this.callbacks.onStateChange('idle');
      }
    };

    this.recognition = rec;
    try {
      rec.start();
    } catch (err) {
      this.isListening = false;
      const msg = err instanceof Error ? err.message : 'Could not start speech recognition';
      this.callbacks.onStateChange('error', msg);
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
