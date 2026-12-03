import type { ApiConfig, PortraitRecord } from '../types';
import { normalizeCharacterKey } from '../storage/portraitCache';

/**
 * Formats a casual spoken character request into a clean, centered, front-facing
 * stylized character portrait prompt so MediaPipe landmark alignment succeeds reliably
 * and responsible-design guardrails bias toward fictional/stylized characters.
 */
export function buildPortraitPrompt(characterName: string): string {
  const sanitized = characterName.trim().slice(0, 120);
  return [
    `photorealistic close-up front-facing studio portrait photograph of ${sanitized}`,
    'looking straight into the camera',
    'neutral relaxed expression',
    'natural realistic skin texture and lighting',
    'even soft diffused studio light',
    'centered head and shoulders filling frame',
    '85mm DSLR portrait photography, sharp focus, ultra realistic',
  ].join(', ');
}

function blobToDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to encode portrait image'));
    reader.readAsDataURL(blob);
  });
}

async function fetchImageAsDataUrl(url: string): Promise<string> {
  if (url.startsWith('data:image/')) return url;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Could not download generated portrait (HTTP ${response.status})`);
  }
  const blob = await response.blob();
  return blobToDataUrl(blob);
}

export function loadImageElement(dataUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode portrait image'));
    img.src = dataUrl;
  });
}

interface FalImageResponse {
  images?: Array<{ url?: string; content_type?: string }>;
  image?: { url?: string };
  url?: string;
  imageUrl?: string;
  detail?: string;
  error?: string;
}

/**
 * Generates a single character portrait via FLUX.1 [schnell] (BYOK fal.ai or
 * user-supplied Cloudflare Worker / Replicate proxy), extracts exact face UV
 * coordinates using MediaPipe IMAGE mode, and returns a cache-ready PortraitRecord.
 */
export async function generateCharacterPortrait(
  characterName: string,
  config: ApiConfig,
  extractUvs: (img: HTMLImageElement) => Promise<number[] | null>
): Promise<PortraitRecord> {
  const prompt = buildPortraitPrompt(characterName);
  let imageUrl: string | undefined;

  if (config.provider === 'fal') {
    const key = config.falApiKey.trim().replace(/^(?:Key|Bearer)\s+/i, '');
    if (!key) {
      throw new Error(
        'Add your fal.ai API key in the AI Studio tab (BYOK) or upload a local character image.'
      );
    }

    let res: Response;
    try {
      res = await fetch('https://fal.run/fal-ai/flux/schnell', {
        method: 'POST',
        headers: {
          Authorization: `Key ${key}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          prompt,
          image_size: { width: 512, height: 512 },
          num_inference_steps: 4,
          num_images: 1,
          enable_safety_checker: true,
          output_format: 'jpeg',
          sync_mode: true, // Returns inline base64 data URI directly (avoids image-CDN CORS)
        }),
      });
    } catch (networkErr) {
      const detail = networkErr instanceof Error ? networkErr.message : String(networkErr);
      throw new Error(
        `Network/CORS error reaching fal.ai (${detail}). If your browser blocks direct fal.run calls, switch Provider Mode to Custom Proxy URL (e.g. a free Cloudflare Worker).`
      );
    }

    const data = (await res.json().catch(() => ({}))) as FalImageResponse;
    if (!res.ok) {
      const serverMsg =
        typeof data.detail === 'string'
          ? data.detail
          : typeof data.error === 'string'
            ? data.error
            : JSON.stringify(data.detail ?? data.error ?? '');
      const keyHint = !key.includes(':')
        ? ' Note: fal.ai keys usually have the format key_id:key_secret.'
        : '';
      throw new Error(
        `fal.ai HTTP ${res.status}: ${serverMsg || 'Request rejected'}.${keyHint}`
      );
    }

    imageUrl = data.images?.[0]?.url ?? data.image?.url ?? data.url;
  } else {
    const proxyUrl = config.proxyUrl.trim();
    if (!proxyUrl) {
      throw new Error('Enter your Cloudflare Worker or custom proxy URL in AI Generator settings.');
    }

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (config.proxyAuthToken.trim()) {
      headers.Authorization = `Bearer ${config.proxyAuthToken.trim()}`;
    }

    const res = await fetch(proxyUrl, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        character: characterName.trim(),
        prompt,
        width: 512,
        height: 512,
      }),
    });

    const data = (await res.json().catch(() => ({}))) as FalImageResponse;
    if (!res.ok) {
      throw new Error(data.detail || data.error || `Proxy request failed (HTTP ${res.status}).`);
    }

    imageUrl = data.images?.[0]?.url ?? data.image?.url ?? data.imageUrl ?? data.url;
  }

  if (!imageUrl) {
    throw new Error('Image API responded without an image URL.');
  }

  const imageDataUrl = await fetchImageAsDataUrl(imageUrl);
  const imgEl = await loadImageElement(imageDataUrl);
  const sourceUvs = await extractUvs(imgEl);

  const key = normalizeCharacterKey(characterName);
  return {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
    key,
    displayName: toTitleCase(characterName),
    prompt,
    imageDataUrl,
    sourceUvs,
    createdAt: Date.now(),
    source: 'ai',
  };
}

/**
 * Allows testing full portrait-to-face-mesh wrapping for free with any local image file.
 */
export async function importLocalPortraitFile(
  file: File,
  extractUvs: (img: HTMLImageElement) => Promise<number[] | null>
): Promise<PortraitRecord> {
  const imageDataUrl = await blobToDataUrl(file);
  const imgEl = await loadImageElement(imageDataUrl);
  const sourceUvs = await extractUvs(imgEl);

  const baseName = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim() || 'Custom Portrait';
  const key = normalizeCharacterKey(baseName);

  return {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
    key,
    displayName: toTitleCase(baseName),
    prompt: 'Uploaded local portrait',
    imageDataUrl,
    sourceUvs,
    createdAt: Date.now(),
    source: 'upload',
  };
}

async function uploadAudioToFalCdn(audioBlob: Blob, falKey: string): Promise<string> {
  const mime = (audioBlob.type || 'audio/webm').split(';')[0];
  const ext = mime.includes('mp4') ? 'm4a' : mime.includes('wav') ? 'wav' : 'webm';

  const initRes = await fetch(
    'https://rest.alpha.fal.ai/storage/upload/initiate?storage_type=fal-cdn-v3',
    {
      method: 'POST',
      headers: {
        Authorization: `Key ${falKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        file_name: `voice_command.${ext}`,
        content_type: mime,
      }),
    }
  );
  if (!initRes.ok) {
    throw new Error(`fal storage initiate HTTP ${initRes.status}`);
  }
  const initData = (await initRes.json()) as { upload_url?: string; file_url?: string };
  if (!initData.upload_url || !initData.file_url) {
    throw new Error('fal storage did not return upload_url/file_url');
  }

  const putRes = await fetch(initData.upload_url, {
    method: 'PUT',
    headers: { 'Content-Type': mime },
    body: audioBlob,
  });
  if (!putRes.ok) {
    throw new Error(`fal storage upload HTTP ${putRes.status}`);
  }
  return initData.file_url;
}

/**
 * Transcribes a short Push-to-Talk audio clip via fal.ai Wizper (Whisper v3 Turbo)
 * so voice control works reliably even on browsers where Google Web Speech API fails
 * (e.g. Brave, Arc, Firefox, or restricted Chromium builds).
 */
export async function transcribeAudioWithFal(
  audioBlob: Blob,
  config: ApiConfig
): Promise<string> {
  const key = config.falApiKey.trim().replace(/^(?:Key|Bearer)\s+/i, '');
  if (!key) {
    throw new Error('Add your fal.ai API key in AI Studio to use Whisper voice transcription.');
  }

  const audioUrl = await uploadAudioToFalCdn(audioBlob, key);

  const callEndpoint = async (endpoint: string): Promise<string> => {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        Authorization: `Key ${key}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        audio_url: audioUrl,
        task: 'transcribe',
        language: 'en',
      }),
    });
    const data = (await res.json().catch(() => ({}))) as {
      text?: string;
      detail?: string;
      error?: string;
    };
    if (!res.ok) {
      throw new Error(data.detail || data.error || `Whisper HTTP ${res.status}`);
    }
    return (data.text ?? '').trim();
  };

  try {
    return await callEndpoint('https://fal.run/fal-ai/wizper');
  } catch {
    return await callEndpoint('https://fal.run/fal-ai/whisper');
  }
}

function toTitleCase(input: string): string {
  return input
    .trim()
    .split(/\s+/)
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1).toLowerCase() : ''))
    .join(' ');
}
