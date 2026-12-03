import { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { Point3D } from '../filters/oneEuroFilter';

export const FACE_VERTEX_COUNT = 478; // 468 face mesh + 10 iris landmarks
export const CORE_MESH_VERTEX_COUNT = 468;

// Ordered inner-lip loop around the mouth opening (MediaPipe canonical indices)
const INNER_MOUTH_LOOP = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
  308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

// Ordered eye contour loops (anatomical left & right)
const LEFT_EYE_LOOP = [
  33, 246, 161, 160, 159, 158, 157, 173,
  133, 155, 154, 153, 145, 144, 163, 7,
];

const RIGHT_EYE_LOOP = [
  263, 466, 388, 387, 386, 385, 384, 398,
  362, 382, 381, 380, 374, 373, 390, 249,
];

// Iris center indices in the 478-landmark model (468 = left iris center, 473 = right iris center)
const LEFT_IRIS_CENTER = 468;
const RIGHT_IRIS_CENTER = 473;

export interface FaceMeshTopology {
  baseIndices: Uint16Array;
  eyeFillIndices: Uint16Array;
  mouthFillIndices: Uint16Array;
  edgeWeights: Float32Array; // 0 at face oval boundary -> 1 deep inside face
  outerOvalVertices: Set<number>;
}

let cachedTopology: FaceMeshTopology | null = null;

/**
 * Extracts exact triangle topology and boundary feathering weights from
 * MediaPipe's FACE_LANDMARKS_TESSELATION graph once at startup.
 */
export function getFaceMeshTopology(): FaceMeshTopology {
  if (cachedTopology) return cachedTopology;

  const edges = FaceLandmarker.FACE_LANDMARKS_TESSELATION;
  const adj: Set<number>[] = Array.from({ length: CORE_MESH_VERTEX_COUNT }, () => new Set());

  for (const { start, end } of edges) {
    if (start < CORE_MESH_VERTEX_COUNT && end < CORE_MESH_VERTEX_COUNT) {
      adj[start].add(end);
      adj[end].add(start);
    }
  }

  // Extract all unique 3-cliques (triangles) from tessellation graph
  const baseTris: number[] = [];
  for (let u = 0; u < CORE_MESH_VERTEX_COUNT; u++) {
    for (const v of adj[u]) {
      if (v <= u) continue;
      for (const w of adj[u]) {
        if (w <= v) continue;
        if (adj[v].has(w)) {
          baseTris.push(u, v, w);
        }
      }
    }
  }

  // Fan-triangulate eye openings using iris center landmarks (468, 473)
  const eyeFill: number[] = [];
  for (let i = 0; i < LEFT_EYE_LOOP.length; i++) {
    const a = LEFT_EYE_LOOP[i];
    const b = LEFT_EYE_LOOP[(i + 1) % LEFT_EYE_LOOP.length];
    eyeFill.push(LEFT_IRIS_CENTER, a, b);
  }
  for (let i = 0; i < RIGHT_EYE_LOOP.length; i++) {
    const a = RIGHT_EYE_LOOP[i];
    const b = RIGHT_EYE_LOOP[(i + 1) % RIGHT_EYE_LOOP.length];
    eyeFill.push(RIGHT_IRIS_CENTER, a, b);
  }

  // Triangulate inner mouth opening using strip between upper and lower inner lip
  // Upper inner lip: indices 0..10 (left corner 78 -> top center 13 -> right corner 308)
  // Lower inner lip: indices 10..20 (right corner 308 -> bottom center 14 -> left corner 78)
  const mouthFill: number[] = [];
  const half = 10;
  for (let i = 0; i < half; i++) {
    const topA = INNER_MOUTH_LOOP[i];
    const topB = INNER_MOUTH_LOOP[i + 1];
    const botA = INNER_MOUTH_LOOP[(INNER_MOUTH_LOOP.length - i) % INNER_MOUTH_LOOP.length];
    const botB = INNER_MOUTH_LOOP[INNER_MOUTH_LOOP.length - 1 - i];
    if (topA !== botA && topB !== botA) {
      mouthFill.push(topA, topB, botA);
    }
    if (topB !== botB && botA !== botB) {
      mouthFill.push(topB, botB, botA);
    }
  }

  // Compute BFS ring distance from outer face oval for smooth alpha feathering
  const outerOvalVertices = new Set<number>();
  for (const { start, end } of FaceLandmarker.FACE_LANDMARKS_FACE_OVAL) {
    outerOvalVertices.add(start);
    outerOvalVertices.add(end);
  }

  const dist = new Int16Array(FACE_VERTEX_COUNT).fill(-1);
  const queue: number[] = [];
  for (const v of outerOvalVertices) {
    dist[v] = 0;
    queue.push(v);
  }

  let head = 0;
  while (head < queue.length) {
    const curr = queue[head++];
    if (curr >= CORE_MESH_VERTEX_COUNT) continue;
    for (const next of adj[curr]) {
      if (dist[next] === -1) {
        dist[next] = dist[curr] + 1;
        queue.push(next);
      }
    }
  }

  // Convert ring distance into normalized [0, 1] feather weight
  // 0 = outermost oval vertex, 1 = 3+ rings inside face
  const edgeWeights = new Float32Array(FACE_VERTEX_COUNT);
  for (let i = 0; i < FACE_VERTEX_COUNT; i++) {
    if (i >= CORE_MESH_VERTEX_COUNT) {
      edgeWeights[i] = 1.0; // iris centers are deep inside face
    } else if (dist[i] < 0) {
      edgeWeights[i] = 1.0;
    } else {
      edgeWeights[i] = Math.min(1.0, dist[i] / 3.0);
    }
  }

  cachedTopology = {
    baseIndices: new Uint16Array(baseTris),
    eyeFillIndices: new Uint16Array(eyeFill),
    mouthFillIndices: new Uint16Array(mouthFill),
    edgeWeights,
    outerOvalVertices,
  };
  return cachedTopology;
}

/**
 * Computes consistent planar UVs for any 478-landmark face by bounding-box
 * normalizing the face in its frontal local frame. Used for procedural textures
 * and as a fallback when a generated non-human portrait has no detectable human face.
 */
export function computeCanonicalFaceUvs(landmarks: Point3D[]): Float32Array {
  const uvs = new Float32Array(FACE_VERTEX_COUNT * 2);

  // Measure face bounding box using key face oval landmarks
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  const count = Math.min(landmarks.length, FACE_VERTEX_COUNT);
  for (let i = 0; i < count; i++) {
    const p = landmarks[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const width = Math.max(maxX - minX, 1e-4);
  const height = Math.max(maxY - minY, 1e-4);

  // Map normalized face bounds into [0.14, 0.86] of the texture so painted portraits
  // and procedural masks have breathing room around the forehead/chin.
  for (let i = 0; i < count; i++) {
    const p = landmarks[i];
    const u = 0.14 + ((p.x - minX) / width) * 0.72;
    const v = 0.86 - ((p.y - minY) / height) * 0.72; // flip Y for WebGL texture coords
    uvs[i * 2] = u;
    uvs[i * 2 + 1] = v;
  }

  return uvs;
}

/**
 * Orients every triangle (a, b, c) strictly counter-clockwise in 2D screen space
 * (positive signed area in X-right, Y-up coordinates) so vertex normals are 100%
 * smooth and consistent — eliminating faceted alternating light/dark triangles.
 */
export function orientTrianglesCCW(indices: Uint16Array, landmarks: Point3D[]): Uint16Array {
  const oriented = new Uint16Array(indices.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i];
    const b = indices[i + 1];
    const c = indices[i + 2];
    const pa = landmarks[a];
    const pb = landmarks[b];
    const pc = landmarks[c];
    if (pa && pb && pc) {
      // Screen coords: x goes right, y goes UP (1 - lm.y)
      const ax = pa.x;
      const ay = 1 - pa.y;
      const bx = pb.x;
      const by = 1 - pb.y;
      const cx = pc.x;
      const cy = 1 - pc.y;
      const cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      if (cross < 0) {
        oriented[i] = a;
        oriented[i + 1] = c;
        oriented[i + 2] = b;
        continue;
      }
    }
    oriented[i] = a;
    oriented[i + 1] = b;
    oriented[i + 2] = c;
  }
  return oriented;
}

/**
 * Converts 478 normalized portrait image landmarks directly into WebGL UV coordinates
 * so every eye, brow, nose, and lip vertex aligns pixel-for-pixel to the generated portrait.
 * Gently pulls outermost oval UVs inward by ~3% toward the face center so studio background
 * pixels never bleed onto the jawline or cheeks.
 */
export function landmarksToPortraitUvs(portraitLandmarks: Point3D[]): number[] {
  const topology = getFaceMeshTopology();
  const uvs = new Array<number>(FACE_VERTEX_COUNT * 2).fill(0.5);
  const count = Math.min(portraitLandmarks.length, FACE_VERTEX_COUNT);
  const center = portraitLandmarks[168] ?? portraitLandmarks[1] ?? { x: 0.5, y: 0.5, z: 0 };

  for (let i = 0; i < count; i++) {
    const lm = portraitLandmarks[i];
    const edgeFactor = 1 - topology.edgeWeights[i]; // 1 at outer oval, 0 deep inside face
    const inset = edgeFactor * 0.035;
    const x = lm.x + (center.x - lm.x) * inset;
    const y = lm.y + (center.y - lm.y) * inset;
    uvs[i * 2] = Math.min(1, Math.max(0, x));
    uvs[i * 2 + 1] = Math.min(1, Math.max(0, 1 - y));
  }
  return uvs;
}
