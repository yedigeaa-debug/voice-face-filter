/**
 * One Euro Filter (Casiez, Roussel, Vogel — CHI 2012)
 * Adaptive low-pass filter that eliminates webcam landmark jitter while
 * preserving fast head turns and sharp blink/speech motion.
 */
class LowPassFilter {
  private y = 0;
  private s = 0;
  private initialized = false;

  reset(): void {
    this.initialized = false;
  }

  filter(value: number, alpha: number): number {
    if (!this.initialized) {
      this.s = value;
      this.y = value;
      this.initialized = true;
      return value;
    }
    const result = alpha * value + (1 - alpha) * this.s;
    this.y = value;
    this.s = result;
    return result;
  }

  lastRaw(): number {
    return this.y;
  }

  isInitialized(): boolean {
    return this.initialized;
  }
}

export class OneEuroFilter {
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;
  private xFilter = new LowPassFilter();
  private dxFilter = new LowPassFilter();
  private lastTimeMs: number | null = null;

  constructor(minCutoff = 1.2, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  setParams(minCutoff: number, beta: number): void {
    this.minCutoff = minCutoff;
    this.beta = beta;
  }

  reset(): void {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTimeMs = null;
  }

  private static alpha(cutoff: number, dtSec: number): number {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dtSec);
  }

  filter(value: number, timestampMs: number): number {
    if (this.lastTimeMs === null) {
      this.lastTimeMs = timestampMs;
      return this.xFilter.filter(value, 1);
    }

    const dtSec = Math.max((timestampMs - this.lastTimeMs) / 1000, 1 / 240);
    this.lastTimeMs = timestampMs;

    const dValue = this.xFilter.isInitialized()
      ? (value - this.xFilter.lastRaw()) / dtSec
      : 0;
    const edValue = this.dxFilter.filter(dValue, OneEuroFilter.alpha(this.dCutoff, dtSec));
    const cutoff = this.minCutoff + this.beta * Math.abs(edValue);
    return this.xFilter.filter(value, OneEuroFilter.alpha(cutoff, dtSec));
  }
}

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

/**
 * Smooths 478 3D MediaPipe landmarks using per-axis One Euro Filters.
 */
export class LandmarkSmoother {
  private filtersX: OneEuroFilter[] = [];
  private filtersY: OneEuroFilter[] = [];
  private filtersZ: OneEuroFilter[] = [];
  private output: Point3D[] = [];
  private smoothingStrength = 0.35;

  private computeParams(): { minCutoff: number; beta: number } {
    // Landmarks are in normalized [0, 1] screen coordinates (NOT pixels),
    // so beta must be ~50-120 to eliminate phase lag immediately on fast head turns.
    const minCutoff = 8.0 - this.smoothingStrength * 5.8; // 8.0 Hz down to 2.2 Hz at rest
    const beta = 120.0 - this.smoothingStrength * 75.0; // 120 down to 45 for instant motion lock
    return { minCutoff, beta };
  }

  setSmoothing(strength: number): void {
    this.smoothingStrength = Math.min(1, Math.max(0, strength));
    const { minCutoff, beta } = this.computeParams();
    for (let i = 0; i < this.filtersX.length; i++) {
      this.filtersX[i].setParams(minCutoff, beta);
      this.filtersY[i].setParams(minCutoff, beta);
      this.filtersZ[i].setParams(minCutoff, beta);
    }
  }

  reset(): void {
    for (let i = 0; i < this.filtersX.length; i++) {
      this.filtersX[i].reset();
      this.filtersY[i].reset();
      this.filtersZ[i].reset();
    }
  }

  filter(landmarks: Point3D[], timestampMs: number): Point3D[] {
    if (this.smoothingStrength <= 0.02) {
      return landmarks;
    }

    const count = landmarks.length;
    if (this.filtersX.length !== count) {
      const { minCutoff, beta } = this.computeParams();
      this.filtersX = Array.from({ length: count }, () => new OneEuroFilter(minCutoff, beta));
      this.filtersY = Array.from({ length: count }, () => new OneEuroFilter(minCutoff, beta));
      this.filtersZ = Array.from({ length: count }, () => new OneEuroFilter(minCutoff, beta));
      this.output = Array.from({ length: count }, () => ({ x: 0, y: 0, z: 0 }));
    }

    for (let i = 0; i < count; i++) {
      const lm = landmarks[i];
      const out = this.output[i];
      out.x = this.filtersX[i].filter(lm.x, timestampMs);
      out.y = this.filtersY[i].filter(lm.y, timestampMs);
      out.z = this.filtersZ[i].filter(lm.z, timestampMs);
    }
    return this.output;
  }
}

/**
 * Smooths MediaPipe's 52 ARKit blendshape scores.
 */
export class BlendshapeSmoother {
  private filters = new Map<string, OneEuroFilter>();
  private smoothingStrength = 0.35;

  setSmoothing(strength: number): void {
    this.smoothingStrength = Math.min(1, Math.max(0, strength));
    const minCutoff = 6.5 - this.smoothingStrength * 4.5;
    const beta = 25.0 - this.smoothingStrength * 15.0;
    for (const f of this.filters.values()) {
      f.setParams(minCutoff, beta);
    }
  }

  reset(): void {
    for (const f of this.filters.values()) {
      f.reset();
    }
  }

  filter(raw: Record<string, number>, timestampMs: number): Record<string, number> {
    if (this.smoothingStrength <= 0.02) {
      return raw;
    }
    const result: Record<string, number> = {};
    const minCutoff = 6.5 - this.smoothingStrength * 4.5;
    const beta = 25.0 - this.smoothingStrength * 15.0;
    for (const [key, val] of Object.entries(raw)) {
      let f = this.filters.get(key);
      if (!f) {
        f = new OneEuroFilter(minCutoff, beta);
        this.filters.set(key, f);
      }
      result[key] = Math.min(1, Math.max(0, f.filter(val, timestampMs)));
    }
    return result;
  }
}
