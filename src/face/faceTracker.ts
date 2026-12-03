import {
  FaceLandmarker,
  FilesetResolver,
  type FaceLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type { Point3D } from '../filters/oneEuroFilter';
import { landmarksToPortraitUvs } from './faceTopology';

// Keep WASM bundle pinned to the installed @mediapipe/tasks-vision version.
// Loaded dynamically at runtime so large binary weights are never committed to Git.
const TASKS_VISION_WASM_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';

const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export interface TrackerInitInfo {
  delegate: 'GPU' | 'CPU';
  webGpuSupported: boolean;
}

export type VideoDetectOutcome =
  | { status: 'unchanged' }
  | { status: 'updated'; result: FaceLandmarkerResult };

/**
 * Probes WebGPU support safely (per guide: Firefox Linux/Intel Mac/Android and
 * some Chrome Linux builds still fall back to WebGL/WASM).
 */
export async function detectWebGpuSupport(): Promise<boolean> {
  try {
    const nav = navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

export class FaceTracker {
  private videoLandmarker: FaceLandmarker | null = null;
  private imageLandmarker: FaceLandmarker | null = null;
  private visionResolver: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private delegate: 'GPU' | 'CPU' = 'GPU';
  private webGpuSupported = false;
  private lastVideoTime = -1;

  async init(): Promise<TrackerInitInfo> {
    this.webGpuSupported = await detectWebGpuSupport();
    this.visionResolver = await FilesetResolver.forVisionTasks(TASKS_VISION_WASM_CDN);

    try {
      this.videoLandmarker = await FaceLandmarker.createFromOptions(this.visionResolver, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_URL,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1, // Built-in MediaPipe temporal smoothing activates when numFaces === 1
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.35,
        minFacePresenceConfidence: 0.35,
        minTrackingConfidence: 0.25,
      });
      this.delegate = 'GPU';
    } catch (gpuError) {
      console.warn('MediaPipe GPU delegate unavailable, falling back to CPU:', gpuError);
      this.videoLandmarker = await FaceLandmarker.createFromOptions(this.visionResolver, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.35,
        minFacePresenceConfidence: 0.35,
        minTrackingConfidence: 0.25,
      });
      this.delegate = 'CPU';
    }

    return {
      delegate: this.delegate,
      webGpuSupported: this.webGpuSupported,
    };
  }

  /**
   * Runs face detection on the UNMIRRORED HTMLVideoElement so *Left / *Right
   * blendshapes stay anatomically accurate. Returns `{ status: 'unchanged' }`
   * on intermediate display refreshes (e.g. 60Hz/120Hz screens with a 30 FPS webcam)
   * so callers keep rendering the active mask instead of hiding it.
   */
  detectForVideo(video: HTMLVideoElement, timestampMs: number): VideoDetectOutcome {
    if (!this.videoLandmarker) return { status: 'unchanged' };
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return { status: 'unchanged' };
    if (video.currentTime === this.lastVideoTime) return { status: 'unchanged' };
    this.lastVideoTime = video.currentTime;
    return {
      status: 'updated',
      result: this.videoLandmarker.detectForVideo(video, timestampMs),
    };
  }

  /**
   * Runs one-shot landmark detection on a generated or uploaded character portrait
   * so we can align its eyes, nose, and lips pixel-for-pixel onto the live 3D face mesh.
   * Returns null gracefully for non-human characters (e.g. robots/animals) so the engine
   * falls back to canonical face UVs.
   */
  async extractPortraitUvs(image: HTMLImageElement | HTMLCanvasElement): Promise<number[] | null> {
    if (!this.visionResolver) return null;

    if (!this.imageLandmarker) {
      try {
        this.imageLandmarker = await FaceLandmarker.createFromOptions(this.visionResolver, {
          baseOptions: {
            modelAssetPath: FACE_LANDMARKER_MODEL_URL,
            delegate: this.delegate,
          },
          runningMode: 'IMAGE',
          numFaces: 1,
          outputFaceBlendshapes: false,
          outputFacialTransformationMatrixes: false,
          minFaceDetectionConfidence: 0.3,
        });
      } catch (err) {
        console.warn('Could not initialize portrait IMAGE landmarker:', err);
        return null;
      }
    }

    try {
      const result = this.imageLandmarker.detect(image);
      const landmarks = result.faceLandmarks?.[0] as Point3D[] | undefined;
      if (!landmarks || landmarks.length < 468) {
        return null;
      }
      return landmarksToPortraitUvs(landmarks);
    } catch (err) {
      console.warn('Portrait landmark detection skipped:', err);
      return null;
    }
  }

  getInfo(): TrackerInitInfo {
    return {
      delegate: this.delegate,
      webGpuSupported: this.webGpuSupported,
    };
  }

  dispose(): void {
    this.videoLandmarker?.close();
    this.imageLandmarker?.close();
    this.videoLandmarker = null;
    this.imageLandmarker = null;
  }
}
