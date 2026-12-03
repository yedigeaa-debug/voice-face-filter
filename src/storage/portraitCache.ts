import type { ApiConfig, PortraitRecord, RenderSettings } from '../types';

const DB_NAME = 'voice-face-filter-db';
const DB_VERSION = 1;
const STORE_PORTRAITS = 'portraits';

const LS_API_CONFIG_KEY = 'vff_byok_config_v1';
const LS_RENDER_SETTINGS_KEY = 'vff_render_settings_v1';

export const DEFAULT_API_CONFIG: ApiConfig = {
  provider: 'fal',
  falApiKey: '',
  proxyUrl: '',
  proxyAuthToken: '',
};

export const DEFAULT_RENDER_SETTINGS: RenderSettings = {
  mirrored: true,
  maskOpacity: 0.94,
  edgeFeather: 0.45,
  smoothing: 0.55,
  cutoutEyes: false,
  cutoutMouth: false,
  showWireframe: false,
  cleanFeedMode: false,
};

export function normalizeCharacterKey(name: string): string {
  return name
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9\s-]/g, '')
    .replace(/\s+/g, ' ');
}

export function loadApiConfig(): ApiConfig {
  try {
    const raw = localStorage.getItem(LS_API_CONFIG_KEY);
    if (!raw) return { ...DEFAULT_API_CONFIG };
    const parsed = JSON.parse(raw) as Partial<ApiConfig>;
    return { ...DEFAULT_API_CONFIG, ...parsed };
  } catch {
    return { ...DEFAULT_API_CONFIG };
  }
}

export function saveApiConfig(config: ApiConfig): void {
  try {
    localStorage.setItem(LS_API_CONFIG_KEY, JSON.stringify(config));
  } catch {
    // ignore storage quota / private mode failures
  }
}

export function loadRenderSettings(): RenderSettings {
  try {
    const raw = localStorage.getItem(LS_RENDER_SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_RENDER_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<RenderSettings>;
    return { ...DEFAULT_RENDER_SETTINGS, ...parsed, cleanFeedMode: false };
  } catch {
    return { ...DEFAULT_RENDER_SETTINGS };
  }
}

export function saveRenderSettings(settings: RenderSettings): void {
  try {
    localStorage.setItem(LS_RENDER_SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // ignore
  }
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_PORTRAITS)) {
        const store = db.createObjectStore(STORE_PORTRAITS, { keyPath: 'key' });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export async function getCachedPortrait(characterName: string): Promise<PortraitRecord | null> {
  const key = normalizeCharacterKey(characterName);
  if (!key) return null;
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PORTRAITS, 'readonly');
      const req = tx.objectStore(STORE_PORTRAITS).get(key);
      req.onsuccess = () => resolve((req.result as PortraitRecord | undefined) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function saveCachedPortrait(record: PortraitRecord): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_PORTRAITS, 'readwrite');
    tx.objectStore(STORE_PORTRAITS).put(record);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listCachedPortraits(): Promise<PortraitRecord[]> {
  try {
    const db = await openDb();
    const records: PortraitRecord[] = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_PORTRAITS, 'readonly');
      const req = tx.objectStore(STORE_PORTRAITS).getAll();
      req.onsuccess = () => resolve((req.result as PortraitRecord[]) ?? []);
      req.onerror = () => reject(req.error);
    });
    return records.sort((a, b) => b.createdAt - a.createdAt);
  } catch {
    return [];
  }
}

export async function deleteCachedPortrait(key: string): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_PORTRAITS, 'readwrite');
    tx.objectStore(STORE_PORTRAITS).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function clearPortraitCache(): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_PORTRAITS, 'readwrite');
    tx.objectStore(STORE_PORTRAITS).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
