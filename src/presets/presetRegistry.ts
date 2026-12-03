import * as THREE from 'three';
import type { BlendshapeMap, PresetDefinition, PresetId } from '../types';

export const PRESETS: PresetDefinition[] = [
  {
    id: 'none',
    name: 'Original Camera',
    tagline: 'Clean passthrough webcam feed',
    keywords: ['none', 'off', 'normal', 'reset', 'original', 'clear', 'remove', 'human', 'me'],
    accentColor: '#94a3b8',
    badge: 'OFF',
  },
  {
    id: 'cyberpunk-samurai',
    name: 'Cyberpunk Samurai',
    tagline: 'Neon visor mask, carbon plates & reactive oni horns',
    keywords: ['cyberpunk', 'samurai', 'cyber', 'neon', 'oni', 'ninja', 'ronin', 'android', 'cyborg'],
    accentColor: '#00f0ff',
    badge: '3D + FX',
  },
  {
    id: 'pirate-cat',
    name: 'Pirate Cat',
    tagline: 'Feline markings, 3D cat ears, eyepatch & tricorne hat',
    keywords: ['pirate', 'cat', 'kitty', 'feline', 'captain', 'corsair', 'buccaneer'],
    accentColor: '#f59e0b',
    badge: '3D + AR',
  },
  {
    id: 'ice-wizard',
    name: 'Ice Wizard',
    tagline: 'Crystalline frost shader, glacial eyes & floating ice crown',
    keywords: ['ice', 'wizard', 'frost', 'frozen', 'mage', 'snow', 'winter', 'glacier', 'sorcerer'],
    accentColor: '#38bdf8',
    badge: 'SHADER',
  },
  {
    id: 'golden-pharaoh',
    name: 'Golden Pharaoh',
    tagline: 'Gilded ceremonial gold & lapis mask with royal uraeus crest',
    keywords: ['pharaoh', 'gold', 'golden', 'egypt', 'egyptian', 'king', 'queen', 'anubis', 'royal'],
    accentColor: '#eab308',
    badge: '3D + MET',
  },
  {
    id: 'neon-kitsune',
    name: 'Neon Kitsune',
    tagline: 'Crimson fox-spirit porcelain mask, fox ears & spirit orbs',
    keywords: ['kitsune', 'fox', 'spirit', 'anime', 'japanese', 'mask', 'demon', 'yokai'],
    accentColor: '#f43f5e',
    badge: '3D + AR',
  },
  {
    id: 'retro-hologram',
    name: 'Retro Hologram',
    tagline: 'Sci-fi scanline projection with reactive HUD halo',
    keywords: ['hologram', 'holo', 'sci-fi', 'scifi', 'matrix', 'wireframe', 'glitch', 'retro', 'alien'],
    accentColor: '#22c55e',
    badge: 'HOLO FX',
  },
];

export interface PresetShaderParams {
  fxMode: number; // 0=standard/portrait, 1=cyberpunk, 2=ice, 3=gold, 4=kitsune, 5=hologram
  accentColor: THREE.Color;
  rimStrength: number;
  defaultCutoutEyes: boolean;
  defaultCutoutMouth: boolean;
}

export function getPresetShaderParams(presetId: PresetId): PresetShaderParams {
  switch (presetId) {
    case 'cyberpunk-samurai':
      return {
        fxMode: 1,
        accentColor: new THREE.Color('#00f0ff'),
        rimStrength: 0.7,
        defaultCutoutEyes: false,
        defaultCutoutMouth: false,
      };
    case 'pirate-cat':
      return {
        fxMode: 0,
        accentColor: new THREE.Color('#f59e0b'),
        rimStrength: 0.25,
        defaultCutoutEyes: true,
        defaultCutoutMouth: true,
      };
    case 'ice-wizard':
      return {
        fxMode: 2,
        accentColor: new THREE.Color('#38bdf8'),
        rimStrength: 0.85,
        defaultCutoutEyes: false,
        defaultCutoutMouth: true,
      };
    case 'golden-pharaoh':
      return {
        fxMode: 3,
        accentColor: new THREE.Color('#facc15'),
        rimStrength: 0.75,
        defaultCutoutEyes: true,
        defaultCutoutMouth: false,
      };
    case 'neon-kitsune':
      return {
        fxMode: 4,
        accentColor: new THREE.Color('#ff2e63'),
        rimStrength: 0.55,
        defaultCutoutEyes: true,
        defaultCutoutMouth: true,
      };
    case 'retro-hologram':
      return {
        fxMode: 5,
        accentColor: new THREE.Color('#22ff88'),
        rimStrength: 0.95,
        defaultCutoutEyes: false,
        defaultCutoutMouth: false,
      };
    default:
      return {
        fxMode: 0,
        accentColor: new THREE.Color('#ffffff'),
        rimStrength: 0.2,
        defaultCutoutEyes: true,
        defaultCutoutMouth: true,
      };
  }
}

/**
 * Matches a spoken/typed character query against built-in presets using
 * exact name or multi-keyword scoring. Returns null if the user asked for
 * a novel character (which then routes to IndexedDB cache / AI portrait gen).
 */
export function matchPresetByQuery(query: string): PresetDefinition | null {
  const normalized = query.toLowerCase().trim();
  if (!normalized) return null;

  // Check exact preset name match first
  for (const preset of PRESETS) {
    if (normalized === preset.name.toLowerCase() || normalized === preset.id) {
      return preset;
    }
  }

  // Score keyword hits; require at least 1 strong hit and avoid matching
  // overly generic requests like "steampunk owl" to "cyberpunk"
  const tokens = normalized.split(/[^a-z0-9]+/).filter(Boolean);
  let bestPreset: PresetDefinition | null = null;
  let bestScore = 0;

  for (const preset of PRESETS) {
    let score = 0;
    for (const kw of preset.keywords) {
      if (tokens.includes(kw)) {
        score += 2;
      } else if (normalized.includes(kw) && kw.length >= 5) {
        score += 1;
      }
    }
    // Require high match ratio for multi-word queries so e.g. "cyberpunk dragon"
    // goes to AI generation instead of always snapping to Cyberpunk Samurai
    const coverage = tokens.length > 0 ? score / (tokens.length * 2) : 0;
    if (score >= 2 && (coverage >= 0.5 || preset.id === 'none')) {
      if (score > bestScore) {
        bestScore = score;
        bestPreset = preset;
      }
    }
  }

  return bestPreset;
}

const textureCache = new Map<PresetId, THREE.CanvasTexture>();

/**
 * Generates high-detail 512x512 procedural face mask textures aligned to
 * canonical MediaPipe UV proportions (forehead ~0.16, eyes ~0.44, nose ~0.58, mouth ~0.71).
 */
export function getPresetTexture(presetId: PresetId): THREE.CanvasTexture {
  const existing = textureCache.get(presetId);
  if (existing) return existing;

  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  if (presetId === 'cyberpunk-samurai') {
    drawCyberpunkSamuraiTexture(ctx, size);
  } else if (presetId === 'pirate-cat') {
    drawPirateCatTexture(ctx, size);
  } else if (presetId === 'ice-wizard') {
    drawIceWizardTexture(ctx, size);
  } else if (presetId === 'golden-pharaoh') {
    drawGoldenPharaohTexture(ctx, size);
  } else if (presetId === 'neon-kitsune') {
    drawNeonKitsuneTexture(ctx, size);
  } else if (presetId === 'retro-hologram') {
    drawRetroHologramTexture(ctx, size);
  } else {
    ctx.clearRect(0, 0, size, size);
  }

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  textureCache.set(presetId, texture);
  return texture;
}

function drawCyberpunkSamuraiTexture(ctx: CanvasRenderingContext2D, s: number): void {
  // Matte carbon-titanium armor base
  const grad = ctx.createRadialGradient(s * 0.5, s * 0.45, 30, s * 0.5, s * 0.5, s * 0.52);
  grad.addColorStop(0, '#1e293b');
  grad.addColorStop(0.65, '#0f172a');
  grad.addColorStop(1, '#020617');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Subtle carbon hex pattern
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  for (let y = 0; y < s; y += 14) {
    for (let x = 0; x < s; x += 16) {
      ctx.strokeRect(x + ((y / 14) % 2) * 8, y, 10, 10);
    }
  }

  // Armor panel seam lines
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(s * 0.5, s * 0.12);
  ctx.lineTo(s * 0.5, s * 0.88);
  ctx.moveTo(s * 0.16, s * 0.52);
  ctx.lineTo(s * 0.36, s * 0.6);
  ctx.lineTo(s * 0.64, s * 0.6);
  ctx.lineTo(s * 0.84, s * 0.52);
  ctx.stroke();

  // Glowing neon cyan circuit traces
  ctx.strokeStyle = '#00f0ff';
  ctx.shadowColor = '#00f0ff';
  ctx.shadowBlur = 12;
  ctx.lineWidth = 3.5;

  // Cheek circuits
  for (const side of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(s * (0.5 + side * 0.06), s * 0.25);
    ctx.lineTo(s * (0.5 + side * 0.18), s * 0.32);
    ctx.lineTo(s * (0.5 + side * 0.28), s * 0.32);
    ctx.moveTo(s * (0.5 + side * 0.1), s * 0.56);
    ctx.lineTo(s * (0.5 + side * 0.22), s * 0.64);
    ctx.lineTo(s * (0.5 + side * 0.3), s * 0.58);
    ctx.stroke();
  }

  // Glowing magenta Oni eye visor slit
  ctx.fillStyle = '#ff007a';
  ctx.shadowColor = '#ff007a';
  ctx.shadowBlur = 22;
  ctx.beginPath();
  ctx.roundRect(s * 0.22, s * 0.39, s * 0.56, s * 0.085, 18);
  ctx.fill();

  // Inner bright cyan visor core
  ctx.fillStyle = '#a5f3fc';
  ctx.shadowColor = '#00f0ff';
  ctx.shadowBlur = 10;
  ctx.fillRect(s * 0.26, s * 0.422, s * 0.48, s * 0.022);

  // Samurai Menpo (armored jaw respirator) with neon fangs
  ctx.shadowBlur = 0;
  ctx.fillStyle = '#0b1120';
  ctx.strokeStyle = '#ff007a';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(s * 0.25, s * 0.62);
  ctx.lineTo(s * 0.5, s * 0.58);
  ctx.lineTo(s * 0.75, s * 0.62);
  ctx.lineTo(s * 0.68, s * 0.84);
  ctx.lineTo(s * 0.5, s * 0.88);
  ctx.lineTo(s * 0.32, s * 0.84);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Respirator grill vents
  ctx.strokeStyle = '#00f0ff';
  ctx.shadowColor = '#00f0ff';
  ctx.shadowBlur = 8;
  ctx.lineWidth = 4;
  for (let i = -2; i <= 2; i++) {
    ctx.beginPath();
    ctx.moveTo(s * (0.5 + i * 0.055), s * 0.67);
    ctx.lineTo(s * (0.5 + i * 0.045), s * 0.78);
    ctx.stroke();
  }

  // Forehead kanji-inspired emblem
  ctx.fillStyle = '#ff007a';
  ctx.shadowColor = '#ff007a';
  ctx.shadowBlur = 14;
  ctx.beginPath();
  ctx.moveTo(s * 0.5, s * 0.17);
  ctx.lineTo(s * 0.54, s * 0.25);
  ctx.lineTo(s * 0.5, s * 0.31);
  ctx.lineTo(s * 0.46, s * 0.25);
  ctx.closePath();
  ctx.fill();
}

function drawPirateCatTexture(ctx: CanvasRenderingContext2D, s: number): void {
  // Warm ginger tabby fur gradient
  const grad = ctx.createRadialGradient(s * 0.5, s * 0.55, 25, s * 0.5, s * 0.5, s * 0.48);
  grad.addColorStop(0, '#fff7ed');
  grad.addColorStop(0.35, '#fdba74');
  grad.addColorStop(0.75, '#ea580c');
  grad.addColorStop(1, '#9a3412');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Tabby forehead "M" stripes
  ctx.strokeStyle = '#7c2d12';
  ctx.lineWidth = 10;
  ctx.lineCap = 'round';
  for (const offset of [-0.09, 0, 0.09]) {
    ctx.beginPath();
    ctx.moveTo(s * (0.5 + offset), s * 0.16);
    ctx.quadraticCurveTo(s * (0.5 + offset * 0.7), s * 0.26, s * (0.5 + offset * 1.1), s * 0.34);
    ctx.stroke();
  }

  // Cheek stripes
  for (const side of [-1, 1]) {
    for (let i = 0; i < 3; i++) {
      ctx.beginPath();
      ctx.moveTo(s * (0.5 + side * 0.36), s * (0.48 + i * 0.06));
      ctx.lineTo(s * (0.5 + side * 0.22), s * (0.52 + i * 0.045));
      ctx.stroke();
    }
  }

  // Cream muzzle pads
  ctx.fillStyle = '#fffbeb';
  ctx.beginPath();
  ctx.ellipse(s * 0.43, s * 0.66, s * 0.11, s * 0.085, 0, 0, Math.PI * 2);
  ctx.ellipse(s * 0.57, s * 0.66, s * 0.11, s * 0.085, 0, 0, Math.PI * 2);
  ctx.fill();

  // Cute pink feline triangle nose
  ctx.fillStyle = '#fb7185';
  ctx.beginPath();
  ctx.moveTo(s * 0.44, s * 0.56);
  ctx.quadraticCurveTo(s * 0.5, s * 0.54, s * 0.56, s * 0.56);
  ctx.lineTo(s * 0.5, s * 0.63);
  ctx.closePath();
  ctx.fill();

  // Whisker dots & bold whiskers
  ctx.strokeStyle = '#431407';
  ctx.lineWidth = 4;
  for (const side of [-1, 1]) {
    for (let i = -1; i <= 1; i++) {
      ctx.beginPath();
      ctx.moveTo(s * (0.5 + side * 0.12), s * (0.65 + i * 0.025));
      ctx.quadraticCurveTo(
        s * (0.5 + side * 0.26),
        s * (0.63 + i * 0.045),
        s * (0.5 + side * 0.38),
        s * (0.66 + i * 0.06)
      );
      ctx.stroke();
    }
  }

  // Pirate eyepatch strap across forehead & right eye
  ctx.strokeStyle = '#1c1917';
  ctx.lineWidth = 14;
  ctx.beginPath();
  ctx.moveTo(s * 0.15, s * 0.24);
  ctx.lineTo(s * 0.85, s * 0.52);
  ctx.stroke();

  // Leather eyepatch over one eye
  ctx.fillStyle = '#1c1917';
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.ellipse(s * 0.64, s * 0.43, s * 0.095, s * 0.075, 0.12, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Gold scar accent on opposite cheek
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(s * 0.32, s * 0.5);
  ctx.lineTo(s * 0.28, s * 0.61);
  ctx.stroke();
}

function drawIceWizardTexture(ctx: CanvasRenderingContext2D, s: number): void {
  const grad = ctx.createRadialGradient(s * 0.5, s * 0.42, 20, s * 0.5, s * 0.5, s * 0.52);
  grad.addColorStop(0, '#e0f2fe');
  grad.addColorStop(0.45, '#7dd3fc');
  grad.addColorStop(0.8, '#0284c7');
  grad.addColorStop(1, '#0c4a6e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Crystalline frost veins & geometric facets
  ctx.strokeStyle = 'rgba(224, 242, 254, 0.72)';
  ctx.shadowColor = '#38bdf8';
  ctx.shadowBlur = 10;
  ctx.lineWidth = 2.5;

  const drawFrostBranch = (x: number, y: number, angle: number, len: number, depth: number) => {
    if (depth <= 0 || len < 10) return;
    const x2 = x + Math.cos(angle) * len;
    const y2 = y + Math.sin(angle) * len;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    drawFrostBranch(x2, y2, angle - 0.55, len * 0.62, depth - 1);
    drawFrostBranch(x2, y2, angle + 0.55, len * 0.62, depth - 1);
  };

  drawFrostBranch(s * 0.5, s * 0.24, -Math.PI / 2, 42, 3);
  drawFrostBranch(s * 0.28, s * 0.52, -2.5, 45, 3);
  drawFrostBranch(s * 0.72, s * 0.52, -0.64, 45, 3);

  // Glowing glacial rune on forehead
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(s * 0.5, s * 0.17);
  ctx.lineTo(s * 0.55, s * 0.26);
  ctx.lineTo(s * 0.5, s * 0.34);
  ctx.lineTo(s * 0.45, s * 0.26);
  ctx.closePath();
  ctx.stroke();

  // Glowing icy eyes
  for (const cx of [0.35, 0.65]) {
    const eyeGrad = ctx.createRadialGradient(s * cx, s * 0.43, 4, s * cx, s * 0.43, 38);
    eyeGrad.addColorStop(0, '#ffffff');
    eyeGrad.addColorStop(0.45, '#7dd3fc');
    eyeGrad.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = eyeGrad;
    ctx.beginPath();
    ctx.arc(s * cx, s * 0.43, 38, 0, Math.PI * 2);
    ctx.fill();
  }

  // Frosted wizard beard contour on chin
  ctx.fillStyle = 'rgba(240, 249, 255, 0.78)';
  ctx.beginPath();
  ctx.moveTo(s * 0.26, s * 0.72);
  ctx.quadraticCurveTo(s * 0.5, s * 0.94, s * 0.74, s * 0.72);
  ctx.quadraticCurveTo(s * 0.5, s * 0.82, s * 0.26, s * 0.72);
  ctx.fill();
}

function drawGoldenPharaohTexture(ctx: CanvasRenderingContext2D, s: number): void {
  // Burnished gold base
  const grad = ctx.createLinearGradient(0, 0, s, s);
  grad.addColorStop(0, '#fef08a');
  grad.addColorStop(0.35, '#eab308');
  grad.addColorStop(0.7, '#ca8a04');
  grad.addColorStop(1, '#854d0e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Lapis lazuli striped brow & nemes trim
  ctx.fillStyle = '#1d4ed8';
  for (let i = 0; i < 4; i++) {
    ctx.fillRect(s * 0.14, s * (0.14 + i * 0.045), s * 0.72, s * 0.02);
  }

  // Egyptian kohl eyeliner wings
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 8;
  ctx.lineCap = 'round';
  for (const side of [-1, 1]) {
    const cx = s * (0.5 + side * 0.15);
    ctx.beginPath();
    ctx.ellipse(cx, s * 0.43, s * 0.08, s * 0.045, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Winged extension
    ctx.beginPath();
    ctx.moveTo(cx + side * s * 0.075, s * 0.43);
    ctx.lineTo(cx + side * s * 0.15, s * 0.42);
    ctx.stroke();

    // Sculpted lapis eyebrow
    ctx.strokeStyle = '#1e3a8a';
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(s * (0.5 + side * 0.05), s * 0.36);
    ctx.quadraticCurveTo(s * (0.5 + side * 0.16), s * 0.33, s * (0.5 + side * 0.27), s * 0.37);
    ctx.stroke();
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 8;
  }

  // Turquoise & gold scarab jewel on forehead
  ctx.fillStyle = '#06b6d4';
  ctx.strokeStyle = '#fef9c3';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.ellipse(s * 0.5, s * 0.25, s * 0.045, s * 0.06, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Ceremonial braided chin beard stripes
  ctx.fillStyle = '#1e3a8a';
  ctx.fillRect(s * 0.43, s * 0.77, s * 0.14, s * 0.12);
  ctx.fillStyle = '#facc15';
  for (let i = 0; i < 4; i++) {
    ctx.fillRect(s * 0.43, s * (0.785 + i * 0.028), s * 0.14, s * 0.012);
  }
}

function drawNeonKitsuneTexture(ctx: CanvasRenderingContext2D, s: number): void {
  // Porcelain ivory mask base
  const grad = ctx.createRadialGradient(s * 0.5, s * 0.45, 30, s * 0.5, s * 0.5, s * 0.52);
  grad.addColorStop(0, '#ffffff');
  grad.addColorStop(0.7, '#f8fafc');
  grad.addColorStop(1, '#e2e8f0');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Crimson Japanese kitsune markings
  ctx.fillStyle = '#e11d48';
  ctx.strokeStyle = '#e11d48';
  ctx.shadowColor = '#fb7185';
  ctx.shadowBlur = 10;

  // Forehead flame/crescent
  ctx.beginPath();
  ctx.moveTo(s * 0.5, s * 0.16);
  ctx.quadraticCurveTo(s * 0.56, s * 0.24, s * 0.5, s * 0.32);
  ctx.quadraticCurveTo(s * 0.44, s * 0.24, s * 0.5, s * 0.16);
  ctx.fill();

  // Fox eye flame accents & cheek whiskers
  ctx.lineWidth = 7;
  ctx.lineCap = 'round';
  for (const side of [-1, 1]) {
    // Sweeping red eye outline
    ctx.beginPath();
    ctx.moveTo(s * (0.5 + side * 0.06), s * 0.44);
    ctx.quadraticCurveTo(s * (0.5 + side * 0.17), s * 0.37, s * (0.5 + side * 0.29), s * 0.39);
    ctx.stroke();

    // Three Kitsune cheek slashes
    for (let i = 0; i < 3; i++) {
      ctx.beginPath();
      ctx.moveTo(s * (0.5 + side * 0.14), s * (0.54 + i * 0.045));
      ctx.lineTo(s * (0.5 + side * 0.31), s * (0.5 + i * 0.045));
      ctx.stroke();
    }
  }

  // Stylized dark nose & fox smirk
  ctx.shadowBlur = 0;
  ctx.fillStyle = '#0f172a';
  ctx.beginPath();
  ctx.moveTo(s * 0.47, s * 0.57);
  ctx.lineTo(s * 0.53, s * 0.57);
  ctx.lineTo(s * 0.5, s * 0.61);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = '#e11d48';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(s * 0.36, s * 0.7);
  ctx.quadraticCurveTo(s * 0.5, s * 0.76, s * 0.64, s * 0.7);
  ctx.stroke();
}

function drawRetroHologramTexture(ctx: CanvasRenderingContext2D, s: number): void {
  ctx.fillStyle = '#052e16';
  ctx.fillRect(0, 0, s, s);

  // Phosphor green scanlines & cyber grid
  for (let y = 0; y < s; y += 6) {
    ctx.fillStyle = y % 12 === 0 ? 'rgba(34, 255, 136, 0.35)' : 'rgba(16, 185, 129, 0.12)';
    ctx.fillRect(0, y, s, 2);
  }

  ctx.strokeStyle = 'rgba(74, 222, 128, 0.45)';
  ctx.lineWidth = 1.5;
  for (let x = 0; x < s; x += 32) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, s);
    ctx.stroke();
  }

  // Targeting reticles around eyes
  ctx.strokeStyle = '#4ade80';
  ctx.lineWidth = 3;
  for (const cx of [0.35, 0.65]) {
    ctx.beginPath();
    ctx.arc(s * cx, s * 0.43, 30, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(s * cx, s * 0.43, 12, 0, Math.PI * 2);
    ctx.stroke();
  }
}

/**
 * Builds 3D Three.js head-mounted accessories anchored to the user's forehead/crown
 * in normalized head-space (units relative to face width = 1.0).
 */
export function buildPresetAccessories(presetId: PresetId): THREE.Group {
  const group = new THREE.Group();
  group.name = `accessories-${presetId}`;

  if (presetId === 'cyberpunk-samurai') {
    // Twin curved neon oni samurai horns + glowing V-crest on forehead
    const hornGeo = new THREE.ConeGeometry(0.11, 0.65, 12);
    const hornMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      emissive: 0x00f0ff,
      emissiveIntensity: 0.75,
      metalness: 0.85,
      roughness: 0.2,
    });

    for (const side of [-1, 1]) {
      const horn = new THREE.Mesh(hornGeo, hornMat);
      horn.position.set(side * 0.34, 0.56, 0.04);
      horn.rotation.z = -side * 0.42;
      horn.rotation.x = 0.25;
      group.add(horn);
    }

    // Samurai kabuto golden-neon V-crest (Maedate)
    const crestMat = new THREE.MeshStandardMaterial({
      color: 0xff007a,
      emissive: 0xff007a,
      emissiveIntensity: 0.9,
      metalness: 0.7,
      roughness: 0.25,
    });
    const bladeGeo = new THREE.BoxGeometry(0.06, 0.55, 0.03);
    for (const side of [-1, 1]) {
      const blade = new THREE.Mesh(bladeGeo, crestMat);
      blade.position.set(side * 0.14, 0.55, 0.12);
      blade.rotation.z = -side * 0.52;
      group.add(blade);
    }
  } else if (presetId === 'pirate-cat') {
    // 3D Cat Ears
    const outerEarMat = new THREE.MeshStandardMaterial({
      color: 0xea580c,
      roughness: 0.65,
    });
    const innerEarMat = new THREE.MeshStandardMaterial({
      color: 0xfda4af,
      roughness: 0.6,
    });
    const earGeo = new THREE.ConeGeometry(0.19, 0.38, 4);
    const innerGeo = new THREE.ConeGeometry(0.11, 0.26, 4);

    for (const side of [-1, 1]) {
      const earGroup = new THREE.Group();
      const outer = new THREE.Mesh(earGeo, outerEarMat);
      const inner = new THREE.Mesh(innerGeo, innerEarMat);
      inner.position.set(0, -0.02, 0.06);
      earGroup.add(outer, inner);
      earGroup.position.set(side * 0.36, 0.54, 0.02);
      earGroup.rotation.z = -side * 0.28;
      earGroup.name = side < 0 ? 'ear-left' : 'ear-right';
      group.add(earGroup);
    }

    // Pirate Captain Hat perched between the cat ears
    const hatGroup = new THREE.Group();
    const hatMat = new THREE.MeshStandardMaterial({
      color: 0x1c1917,
      roughness: 0.75,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0x78350f,
      emissiveIntensity: 0.25,
      metalness: 0.85,
      roughness: 0.25,
    });
    const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.56, 0.07, 18), hatMat);
    const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.4, 0.34, 16), hatMat);
    crown.position.y = 0.18;
    const band = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.035, 8, 24), goldMat);
    band.rotation.x = Math.PI / 2;
    band.position.y = 0.06;
    const emblem = new THREE.Mesh(new THREE.OctahedronGeometry(0.085, 0), goldMat);
    emblem.position.set(0, 0.2, 0.36);

    hatGroup.add(brim, crown, band, emblem);
    hatGroup.position.set(0, 0.68, -0.02);
    hatGroup.rotation.x = -0.1;
    group.add(hatGroup);
  } else if (presetId === 'ice-wizard') {
    // Floating crystalline frost crown
    const crystalMat = new THREE.MeshStandardMaterial({
      color: 0xbae6fd,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.75,
      transparent: true,
      opacity: 0.88,
      metalness: 0.3,
      roughness: 0.1,
    });
    const spikeCount = 7;
    for (let i = 0; i < spikeCount; i++) {
      const t = (i / (spikeCount - 1)) * Math.PI - Math.PI / 2;
      const height = 0.25 + Math.cos(t) * 0.35;
      const spike = new THREE.Mesh(new THREE.OctahedronGeometry(0.085, 0), crystalMat);
      spike.scale.set(0.85, height / 0.16, 0.85);
      spike.position.set(Math.sin(t) * 0.46, 0.55 + Math.cos(t) * 0.1, Math.cos(t) * 0.12);
      spike.rotation.z = -Math.sin(t) * 0.25;
      spike.userData.baseY = spike.position.y;
      spike.userData.phase = i * 0.9;
      group.add(spike);
    }
  } else if (presetId === 'golden-pharaoh') {
    // Royal Egyptian golden headband + cobra uraeus jewel
    const goldMat = new THREE.MeshStandardMaterial({
      color: 0xfacc15,
      emissive: 0x854d0e,
      emissiveIntensity: 0.3,
      metalness: 0.92,
      roughness: 0.18,
    });
    const lapisMat = new THREE.MeshStandardMaterial({
      color: 0x1d4ed8,
      emissive: 0x1e3a8a,
      emissiveIntensity: 0.35,
      metalness: 0.5,
      roughness: 0.3,
    });
    const circlet = new THREE.Mesh(new THREE.TorusGeometry(0.47, 0.045, 10, 28, Math.PI), goldMat);
    circlet.position.set(0, 0.34, 0.05);
    const jewel = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), lapisMat);
    jewel.position.set(0, 0.56, 0.16);
    const crest = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.32, 6), goldMat);
    crest.position.set(0, 0.72, 0.12);
    group.add(circlet, jewel, crest);
  } else if (presetId === 'neon-kitsune') {
    // Tall stylized Kitsune fox ears + orbiting spirit fire orbs
    const whiteMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.3,
    });
    const crimsonMat = new THREE.MeshStandardMaterial({
      color: 0xf43f5e,
      emissive: 0xe11d48,
      emissiveIntensity: 0.85,
      roughness: 0.25,
    });
    const earGeo = new THREE.ConeGeometry(0.18, 0.56, 4);
    const innerGeo = new THREE.ConeGeometry(0.1, 0.38, 4);

    for (const side of [-1, 1]) {
      const ear = new THREE.Group();
      const outer = new THREE.Mesh(earGeo, whiteMat);
      const inner = new THREE.Mesh(innerGeo, crimsonMat);
      inner.position.set(0, -0.02, 0.06);
      ear.add(outer, inner);
      ear.position.set(side * 0.36, 0.62, 0.02);
      ear.rotation.z = -side * 0.24;
      group.add(ear);
    }

    // Two floating spirit fire orbs (kitsune-bi)
    const orbGeo = new THREE.SphereGeometry(0.075, 14, 14);
    for (const side of [-1, 1]) {
      const orb = new THREE.Mesh(orbGeo, crimsonMat);
      orb.position.set(side * 0.68, 0.35, 0.05);
      orb.userData.orbitSide = side;
      group.add(orb);
    }
  } else if (presetId === 'retro-hologram') {
    // Floating sci-fi holographic HUD ring around head
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x22ff88,
      wireframe: true,
      transparent: true,
      opacity: 0.65,
    });
    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.015, 6, 36), ringMat);
    ring1.position.set(0, 0.45, -0.05);
    ring1.rotation.x = Math.PI / 2.6;
    ring1.userData.spinSpeed = 0.9;
    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(0.72, 0.01, 6, 36), ringMat);
    ring2.position.set(0, 0.45, -0.05);
    ring2.rotation.x = Math.PI / 2.2;
    ring2.userData.spinSpeed = -0.6;
    group.add(ring1, ring2);
  }

  return group;
}

/**
 * Animates 3D accessories subtly based on live time and 52 ARKit blendshapes
 * (e.g. brow raise perks ears, jaw open flares holographic rings / frost crown).
 */
export function animatePresetAccessories(
  group: THREE.Group,
  presetId: PresetId,
  timeSec: number,
  blendshapes: BlendshapeMap
): void {
  const browUp =
    ((blendshapes.browInnerUp ?? 0) +
      (blendshapes.browOuterUpLeft ?? 0) +
      (blendshapes.browOuterUpRight ?? 0)) /
    3;
  const jawOpen = blendshapes.jawOpen ?? 0;

  if (presetId === 'ice-wizard') {
    for (const child of group.children) {
      if (typeof child.userData.baseY === 'number') {
        const phase = child.userData.phase as number;
        child.position.y =
          child.userData.baseY + Math.sin(timeSec * 2.5 + phase) * 0.03 + jawOpen * 0.06;
        child.rotation.y = timeSec * 1.1 + phase;
      }
    }
  } else if (presetId === 'pirate-cat') {
    for (const child of group.children) {
      if (child.name === 'ear-left') {
        child.rotation.z = 0.28 + browUp * 0.18 + Math.sin(timeSec * 2.1) * 0.02;
      } else if (child.name === 'ear-right') {
        child.rotation.z = -0.28 - browUp * 0.18 - Math.sin(timeSec * 2.1) * 0.02;
      }
    }
  } else if (presetId === 'neon-kitsune') {
    for (const child of group.children) {
      if (typeof child.userData.orbitSide === 'number') {
        const side = child.userData.orbitSide as number;
        child.position.y = 0.35 + Math.sin(timeSec * 3.0 + side) * 0.09 + browUp * 0.1;
        child.position.x = side * (0.68 + Math.cos(timeSec * 2.0) * 0.06);
        const s = 1 + jawOpen * 0.45;
        child.scale.setScalar(s);
      }
    }
  } else if (presetId === 'retro-hologram') {
    for (const child of group.children) {
      if (typeof child.userData.spinSpeed === 'number') {
        child.rotation.z += (child.userData.spinSpeed as number) * 0.015 * (1 + jawOpen * 2);
      }
    }
  }
}
