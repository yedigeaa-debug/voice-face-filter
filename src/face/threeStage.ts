import * as THREE from 'three';
import type { Point3D } from '../filters/oneEuroFilter';
import {
  FACE_VERTEX_COUNT,
  computeCanonicalFaceUvs,
  getFaceMeshTopology,
  orientTrianglesCCW,
  type FaceMeshTopology,
} from './faceTopology';
import {
  animatePresetAccessories,
  buildPresetAccessories,
  getPresetShaderParams,
  getPresetTexture,
} from '../presets/presetRegistry';
import type {
  ActiveCharacter,
  BlendshapeMap,
  PortraitRecord,
  PresetId,
  RenderSettings,
} from '../types';

const FACE_VERTEX_SHADER = /* glsl */ `
  attribute float aEdgeWeight;
  varying vec2 vUv;
  varying float vEdgeWeight;
  varying vec3 vNormalView;
  varying vec3 vPos;
  varying float vTopFade;

  void main() {
    vUv = uv;
    vEdgeWeight = aEdgeWeight;
    vPos = position;
    vNormalView = normalize(normalMatrix * normal);
    // Gentle hairline fade near top of face UV so bangs/hair blend seamlessly
    vTopFade = 1.0 - smoothstep(0.72, 0.90, uv.y) * 0.45;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const FACE_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uTexture;
  uniform float uOpacity;
  uniform float uEdgeFeather;
  uniform float uTime;
  uniform int uFxMode;
  uniform vec3 uAccentColor;
  uniform float uRimStrength;
  uniform float uJawOpen;
  uniform float uBrowUp;
  uniform float uFadeIn;
  uniform vec3 uCamTint;

  varying vec2 vUv;
  varying float vEdgeWeight;
  varying vec3 vNormalView;
  varying vec3 vPos;
  varying float vTopFade;

  void main() {
    vec4 tex = texture2D(uTexture, vUv);
    vec3 col = tex.rgb;
    float alpha = tex.a;

    vec3 n = normalize(vNormalView);
    if (!gl_FrontFacing) n = -n;
    vec3 lightDir = normalize(vec3(0.2, 0.35, 1.0));
    float ndotl = clamp(dot(n, lightDir), 0.0, 1.0);
    float fresnel = pow(1.0 - clamp(abs(n.z), 0.0, 1.0), 2.4);

    if (uFxMode == 0) {
      // Photorealistic portrait / natural AR: keep smooth real photo shading
      // without polygonal facets, gently harmonized to live webcam room lighting.
      col *= mix(vec3(1.0), uCamTint, 0.32);
    } else if (uFxMode == 1) {
      // Cyberpunk Samurai: neon pulse + subtle armor scanlines + brow-reactive visor flare
      col *= mix(0.86, 1.16, ndotl);
      float scan = 0.5 + 0.5 * sin(vUv.y * 180.0 - uTime * 6.0);
      col += uAccentColor * scan * 0.06;
      col += vec3(1.0, 0.0, 0.48) * fresnel * (0.45 + uBrowUp * 0.55);
      col += uAccentColor * uJawOpen * 0.14;
    } else if (uFxMode == 2) {
      // Ice Wizard: translucent frosted crystal + shimmering glacial fresnel
      col *= mix(0.84, 1.2, ndotl);
      float shimmer = 0.5 + 0.5 * sin((vUv.x * 24.0 + vUv.y * 18.0) + uTime * 3.5);
      col += vec3(0.75, 0.94, 1.0) * fresnel * (0.65 + shimmer * 0.3 + uJawOpen * 0.35);
      alpha *= 0.92;
    } else if (uFxMode == 3) {
      // Golden Pharaoh: metallic specular sheen
      vec3 halfVec = normalize(lightDir + vec3(0.0, 0.0, 1.0));
      float spec = pow(max(dot(n, halfVec), 0.0), 18.0);
      col *= mix(0.76, 1.16, ndotl);
      col += vec3(1.0, 0.93, 0.6) * spec * 0.5;
      col += uAccentColor * fresnel * 0.32;
    } else if (uFxMode == 4) {
      // Neon Kitsune: satin porcelain + crimson spirit rim glow
      col *= mix(0.88, 1.12, ndotl);
      float pulse = 0.5 + 0.5 * sin(uTime * 4.0);
      col += uAccentColor * fresnel * (0.35 + pulse * 0.25 + uBrowUp * 0.35);
    } else if (uFxMode == 5) {
      // Retro Hologram: phosphor scanlines + chromatic flicker
      float scan = smoothstep(0.25, 0.9, 0.5 + 0.5 * sin(vUv.y * 240.0 - uTime * 12.0));
      float glitch = step(0.96, sin(uTime * 19.0 + vUv.y * 40.0)) * 0.25;
      col = mix(col * 0.55, uAccentColor * (0.7 + scan * 0.65), 0.65);
      col += uAccentColor * (fresnel * 1.1 + glitch + uJawOpen * 0.25);
      alpha *= (0.48 + scan * 0.32 + fresnel * 0.25);
    }

    // Smooth radial edge feathering around the face oval perimeter & hairline
    float featherSpan = max(0.12, uEdgeFeather);
    float edgeAlpha = smoothstep(0.0, featherSpan, vEdgeWeight);
    if (uFxMode == 0) {
      edgeAlpha = pow(edgeAlpha, 0.85) * mix(1.0, vTopFade, 0.55);
    }

    float finalAlpha = alpha * edgeAlpha * uOpacity * uFadeIn;
    if (finalAlpha < 0.004) discard;

    gl_FragColor = vec4(col, finalAlpha);
  }
`;

export class ThreeFaceStage {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.OrthographicCamera;
  private stageRoot: THREE.Group;

  private videoPlane: THREE.Mesh;
  private videoTexture: THREE.VideoTexture | null = null;
  private videoAspect = 16 / 9;
  private viewWidth = 1280;
  private viewHeight = 720;

  private topology: FaceMeshTopology;
  private faceGeometry: THREE.BufferGeometry;
  private faceMaterial: THREE.ShaderMaterial;
  private faceMesh: THREE.Mesh;
  private wireframeMesh: THREE.Mesh;
  private accessoryAnchor: THREE.Group;
  private activeAccessories: THREE.Group | null = null;

  private canonicalUvs: Float32Array | null = null;
  private customPortraitUvs: Float32Array | null = null;
  private portraitTexture: THREE.Texture | null = null;

  private activeCharacter: ActiveCharacter = { kind: 'preset', presetId: 'cyberpunk-samurai' };
  private settings: RenderSettings;
  private fadeProgress = 1;
  private lastCutoutKey = '';
  private startTime = performance.now();
  private indicesOriented = false;
  private lightSampleCanvas = document.createElement('canvas');
  private lightSampleCtx: CanvasRenderingContext2D | null = null;
  private lastLightSampleMs = 0;

  constructor(canvas: HTMLCanvasElement, initialSettings: RenderSettings) {
    this.canvas = canvas;
    this.settings = { ...initialSettings };

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true, // Required for clean snapshot PNG export
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070a12);

    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -1000, 1000);
    this.camera.position.z = 500;

    // Studio lighting for 3D accessories
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(0.4, 0.8, 1.5);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-0.8, 0.4, -0.5);
    this.scene.add(ambientLight, keyLight, rimLight);

    this.stageRoot = new THREE.Group();
    this.scene.add(this.stageRoot);

    // Background webcam video plane
    const planeGeo = new THREE.PlaneGeometry(2, 2);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.videoPlane = new THREE.Mesh(planeGeo, planeMat);
    this.videoPlane.position.z = -100;
    this.videoPlane.renderOrder = 0;
    this.stageRoot.add(this.videoPlane);

    // Face mesh BufferGeometry
    this.topology = getFaceMeshTopology();
    this.faceGeometry = new THREE.BufferGeometry();
    const positions = new Float32Array(FACE_VERTEX_COUNT * 3);
    const uvs = new Float32Array(FACE_VERTEX_COUNT * 2);

    this.faceGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.faceGeometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.faceGeometry.setAttribute(
      'aEdgeWeight',
      new THREE.BufferAttribute(this.topology.edgeWeights, 1)
    );
    this.rebuildFaceIndices(false, false);

    this.faceMaterial = new THREE.ShaderMaterial({
      vertexShader: FACE_VERTEX_SHADER,
      fragmentShader: FACE_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      uniforms: {
        uTexture: { value: getPresetTexture('cyberpunk-samurai') },
        uOpacity: { value: this.settings.maskOpacity },
        uEdgeFeather: { value: this.settings.edgeFeather },
        uTime: { value: 0 },
        uFxMode: { value: 1 },
        uAccentColor: { value: new THREE.Color('#00f0ff') },
        uRimStrength: { value: 0.7 },
        uJawOpen: { value: 0 },
        uBrowUp: { value: 0 },
        uFadeIn: { value: 1 },
        uCamTint: { value: new THREE.Vector3(1, 1, 1) },
      },
    });

    this.lightSampleCanvas.width = 16;
    this.lightSampleCanvas.height = 16;
    this.lightSampleCtx = this.lightSampleCanvas.getContext('2d', { willReadFrequently: true });

    this.faceMesh = new THREE.Mesh(this.faceGeometry, this.faceMaterial);
    this.faceMesh.visible = false;
    this.faceMesh.renderOrder = 10;
    this.faceMesh.frustumCulled = false;
    this.stageRoot.add(this.faceMesh);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: 0.38,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.wireframeMesh = new THREE.Mesh(this.faceGeometry, wireMat);
    this.wireframeMesh.visible = false;
    this.wireframeMesh.renderOrder = 11;
    this.wireframeMesh.frustumCulled = false;
    this.stageRoot.add(this.wireframeMesh);

    // 3D Head-mounted accessories group
    this.accessoryAnchor = new THREE.Group();
    this.accessoryAnchor.visible = false;
    this.stageRoot.add(this.accessoryAnchor);

    this.applyMirror();
    this.applyPresetVisuals('cyberpunk-samurai');
    this.resize();
  }

  getRendererBackend(): 'WebGL2' | 'WebGL' {
    return this.renderer.capabilities.isWebGL2 ? 'WebGL2' : 'WebGL';
  }

  attachVideo(video: HTMLVideoElement): void {
    this.videoTexture?.dispose();
    this.videoTexture = new THREE.VideoTexture(video);
    this.videoTexture.colorSpace = THREE.SRGBColorSpace;
    this.videoTexture.minFilter = THREE.LinearFilter;
    this.videoTexture.magFilter = THREE.LinearFilter;

    const mat = this.videoPlane.material as THREE.MeshBasicMaterial;
    mat.map = this.videoTexture;
    mat.needsUpdate = true;

    if (video.videoWidth > 0 && video.videoHeight > 0) {
      this.videoAspect = video.videoWidth / video.videoHeight;
      this.updateCameraFrustum();
    }
  }

  resize(): void {
    const parent = this.canvas.parentElement;
    const width = Math.max(parent?.clientWidth ?? 1280, 320);
    const height = Math.max(parent?.clientHeight ?? 720, 240);
    this.viewWidth = width;
    this.viewHeight = height;
    this.renderer.setSize(width, height, false);
    this.updateCameraFrustum();
  }

  private getVideoPlaneDimensions(): { planeW: number; planeH: number } {
    const viewAspect = this.viewWidth / this.viewHeight;
    // Cover-fit video inside viewport so there are no black bars in OBS Clean Feed
    if (viewAspect > this.videoAspect) {
      const planeW = this.viewWidth;
      const planeH = planeW / this.videoAspect;
      return { planeW, planeH };
    } else {
      const planeH = this.viewHeight;
      const planeW = planeH * this.videoAspect;
      return { planeW, planeH };
    }
  }

  private updateCameraFrustum(): void {
    const halfW = this.viewWidth / 2;
    const halfH = this.viewHeight / 2;
    this.camera.left = -halfW;
    this.camera.right = halfW;
    this.camera.top = halfH;
    this.camera.bottom = -halfH;
    this.camera.updateProjectionMatrix();

    const { planeW, planeH } = this.getVideoPlaneDimensions();
    this.videoPlane.scale.set(planeW / 2, planeH / 2, 1);
  }

  updateSettings(next: Partial<RenderSettings>): void {
    this.settings = { ...this.settings, ...next };
    this.applyMirror();
    this.faceMaterial.uniforms.uOpacity.value = this.settings.maskOpacity;
    this.faceMaterial.uniforms.uEdgeFeather.value = this.settings.edgeFeather;
    this.rebuildFaceIndices(this.settings.cutoutEyes, this.settings.cutoutMouth);
  }

  private applyMirror(): void {
    // Flip display root ONLY — never flip the <video> element fed to MediaPipe!
    this.stageRoot.scale.x = this.settings.mirrored ? -1 : 1;
  }

  private rebuildFaceIndices(cutoutEyes: boolean, cutoutMouth: boolean): void {
    const key = `${cutoutEyes}-${cutoutMouth}`;
    if (key === this.lastCutoutKey) return;
    this.lastCutoutKey = key;

    const parts: Uint16Array[] = [this.topology.baseIndices];
    if (!cutoutEyes) parts.push(this.topology.eyeFillIndices);
    if (!cutoutMouth) parts.push(this.topology.mouthFillIndices);

    let totalLen = 0;
    for (const p of parts) totalLen += p.length;
    const merged = new Uint16Array(totalLen);
    let offset = 0;
    for (const p of parts) {
      merged.set(p, offset);
      offset += p.length;
    }

    this.faceGeometry.setIndex(new THREE.BufferAttribute(merged, 1));
    this.indicesOriented = false;
  }

  setPreset(presetId: PresetId): void {
    this.activeCharacter = { kind: 'preset', presetId };
    this.customPortraitUvs = null;
    this.fadeProgress = 0;
    this.applyPresetVisuals(presetId);

    // Restore canonical UVs if already calibrated
    if (this.canonicalUvs) {
      this.applyUvBuffer(this.canonicalUvs);
    }
  }

  async setPortraitCharacter(record: PortraitRecord): Promise<void> {
    this.activeCharacter = { kind: 'portrait', record };
    this.clearAccessories();

    const tex = await this.loadTextureFromDataUrl(record.imageDataUrl);
    this.portraitTexture?.dispose();
    this.portraitTexture = tex;

    this.faceMaterial.uniforms.uTexture.value = tex;
    this.faceMaterial.uniforms.uFxMode.value = 0;
    this.faceMaterial.uniforms.uAccentColor.value.set('#38bdf8');
    this.faceMaterial.uniforms.uRimStrength.value = 0.25;
    this.fadeProgress = 0;

    if (record.sourceUvs && record.sourceUvs.length === FACE_VERTEX_COUNT * 2) {
      this.customPortraitUvs = new Float32Array(record.sourceUvs);
      this.applyUvBuffer(this.customPortraitUvs);
    } else {
      this.customPortraitUvs = null;
      if (this.canonicalUvs) {
        this.applyUvBuffer(this.canonicalUvs);
      }
    }
  }

  recalibrateUvs(): void {
    this.canonicalUvs = null;
  }

  private loadTextureFromDataUrl(url: string): Promise<THREE.Texture> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const tex = new THREE.Texture(img);
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.needsUpdate = true;
        resolve(tex);
      };
      img.onerror = () => reject(new Error('Failed to load character texture image'));
      img.src = url;
    });
  }

  private clearAccessories(): void {
    if (this.activeAccessories) {
      this.accessoryAnchor.remove(this.activeAccessories);
      this.activeAccessories = null;
    }
  }

  private applyPresetVisuals(presetId: PresetId): void {
    this.clearAccessories();
    if (presetId === 'none') {
      return;
    }

    const params = getPresetShaderParams(presetId);
    this.faceMaterial.uniforms.uTexture.value = getPresetTexture(presetId);
    this.faceMaterial.uniforms.uFxMode.value = params.fxMode;
    this.faceMaterial.uniforms.uAccentColor.value.copy(params.accentColor);
    this.faceMaterial.uniforms.uRimStrength.value = params.rimStrength;

    const accessories = buildPresetAccessories(presetId);
    if (accessories.children.length > 0) {
      this.activeAccessories = accessories;
      this.accessoryAnchor.add(accessories);
    }
  }

  private applyUvBuffer(uvData: Float32Array): void {
    const uvAttr = this.faceGeometry.getAttribute('uv') as THREE.BufferAttribute;
    uvAttr.array.set(uvData);
    uvAttr.needsUpdate = true;
  }

  /**
   * Updates the 3D face mesh and head-mounted accessories from smoothed landmarks
   * and blendshapes, then renders a single frame.
   */
  renderFrame(
    landmarks: Point3D[] | null,
    blendshapes: BlendshapeMap,
    video?: HTMLVideoElement | null
  ): void {
    if (video && video.videoWidth > 0 && video.videoHeight > 0) {
      const nextAspect = video.videoWidth / video.videoHeight;
      if (Math.abs(nextAspect - this.videoAspect) > 0.005) {
        this.videoAspect = nextAspect;
        this.updateCameraFrustum();
      }
    }

    const timeSec = (performance.now() - this.startTime) / 1000;
    this.fadeProgress = Math.min(1, this.fadeProgress + 0.085);

    const isPassthrough =
      this.activeCharacter.kind === 'preset' && this.activeCharacter.presetId === 'none';

    if (!landmarks || landmarks.length < 468 || isPassthrough) {
      this.faceMesh.visible = false;
      this.wireframeMesh.visible = Boolean(landmarks && this.settings.showWireframe);
      this.accessoryAnchor.visible = false;
      if (landmarks && landmarks.length >= 468 && this.settings.showWireframe) {
        this.updateMeshPositions(landmarks);
      }
      this.renderer.render(this.scene, this.camera);
      return;
    }

    // Orient every triangle CCW once so vertex normals are 100% smooth (zero low-poly facets)
    if (!this.indicesOriented) {
      const idxAttr = this.faceGeometry.getIndex();
      if (idxAttr) {
        const oriented = orientTrianglesCCW(idxAttr.array as Uint16Array, landmarks);
        this.faceGeometry.setIndex(new THREE.BufferAttribute(oriented, 1));
        this.indicesOriented = true;
      }
    }

    // Calibrate fixed per-vertex canonical UVs once on the first neutral/frontal frame
    // so textures never slide when the user opens their mouth or turns their head.
    if (!this.canonicalUvs) {
      this.canonicalUvs = computeCanonicalFaceUvs(landmarks);
      if (!this.customPortraitUvs) {
        this.applyUvBuffer(this.canonicalUvs);
      }
    }

    // Gently match ambient webcam room illumination every ~180ms for natural portrait blending
    const nowMs = performance.now();
    if (video && nowMs - this.lastLightSampleMs > 180) {
      this.lastLightSampleMs = nowMs;
      this.sampleWebcamLighting(video, landmarks);
    }

    const { planeW, planeH } = this.updateMeshPositions(landmarks);

    // Update shader reactive uniforms
    const jawOpen = blendshapes.jawOpen ?? 0;
    const browUp =
      ((blendshapes.browInnerUp ?? 0) +
        (blendshapes.browOuterUpLeft ?? 0) +
        (blendshapes.browOuterUpRight ?? 0)) /
      3;

    this.faceMaterial.uniforms.uTime.value = timeSec;
    this.faceMaterial.uniforms.uJawOpen.value = jawOpen;
    this.faceMaterial.uniforms.uBrowUp.value = browUp;
    this.faceMaterial.uniforms.uFadeIn.value = this.fadeProgress;

    this.faceMesh.visible = true;
    this.wireframeMesh.visible = this.settings.showWireframe;

    // Position and orient 3D head accessories using anatomical landmarks:
    // 234 (right cheek), 454 (left cheek), 10 (forehead top), 152 (chin), 168 (glabella)
    if (this.activeAccessories && this.activeCharacter.kind === 'preset') {
      this.updateAccessoryTransform(landmarks, planeW, planeH);
      animatePresetAccessories(
        this.activeAccessories,
        this.activeCharacter.presetId,
        timeSec,
        blendshapes
      );
      this.accessoryAnchor.visible = true;
    } else {
      this.accessoryAnchor.visible = false;
    }

    this.renderer.render(this.scene, this.camera);
  }

  private updateMeshPositions(landmarks: Point3D[]): { planeW: number; planeH: number } {
    const { planeW, planeH } = this.getVideoPlaneDimensions();
    const posAttr = this.faceGeometry.getAttribute('position') as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;
    const count = Math.min(landmarks.length, FACE_VERTEX_COUNT);

    // Nose bridge / center anchor (landmark 168) for slight outward perimeter expansion
    // so the mask fully covers the jawline and cheeks during fast head turns.
    const anchor = landmarks[168] ?? landmarks[1];
    const cx = (anchor.x - 0.5) * planeW;
    const cy = (0.5 - anchor.y) * planeH;
    const edgeWeights = this.topology.edgeWeights;

    for (let i = 0; i < count; i++) {
      const lm = landmarks[i];
      let x = (lm.x - 0.5) * planeW;
      let y = (0.5 - lm.y) * planeH;
      const z = -lm.z * planeW * 0.85;

      // Slight 1.5% outer perimeter fit keeps edges crisp without pulling in background
      const edgeFactor = 1 - edgeWeights[i]; // 1 at outer oval, 0 inside face
      if (edgeFactor > 0) {
        const expand = 1 + edgeFactor * 0.015;
        x = cx + (x - cx) * expand;
        y = cy + (y - cy) * expand;
      }

      arr[i * 3] = x;
      arr[i * 3 + 1] = y;
      arr[i * 3 + 2] = z;
    }
    posAttr.needsUpdate = true;
    this.faceGeometry.computeVertexNormals();
    return { planeW, planeH };
  }

  private updateAccessoryTransform(landmarks: Point3D[], planeW: number, planeH: number): void {
    const toVec = (idx: number) => {
      const lm = landmarks[idx];
      return new THREE.Vector3(
        (lm.x - 0.5) * planeW,
        (0.5 - lm.y) * planeH,
        -lm.z * planeW * 0.85
      );
    };

    const leftCheek = toVec(454);
    const rightCheek = toVec(234);
    const forehead = toVec(10);
    const chin = toVec(152);
    const glabella = toVec(168);

    // Build orthonormal head basis (X: right-to-left, Y: chin-to-forehead, Z: outward face normal)
    const xAxis = new THREE.Vector3().subVectors(leftCheek, rightCheek);
    const faceWidth = Math.max(xAxis.length(), 1);
    xAxis.normalize();

    const yAxis = new THREE.Vector3().subVectors(forehead, chin).normalize();
    const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize();
    // Re-orthogonalize Y so basis is strictly orthonormal
    yAxis.crossVectors(zAxis, xAxis).normalize();

    const rotMatrix = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);

    this.accessoryAnchor.position.copy(glabella);
    this.accessoryAnchor.quaternion.setFromRotationMatrix(rotMatrix);
    this.accessoryAnchor.scale.setScalar(faceWidth);
  }

  private sampleWebcamLighting(video: HTMLVideoElement, landmarks: Point3D[]): void {
    if (!this.lightSampleCtx || video.videoWidth === 0 || video.videoHeight === 0) return;
    const left = landmarks[234];
    const right = landmarks[454];
    const top = landmarks[10];
    const bot = landmarks[152];
    if (!left || !right || !top || !bot) return;

    const sx = Math.max(0, Math.min(left.x, right.x) * video.videoWidth);
    const sy = Math.max(0, Math.min(top.y, bot.y) * video.videoHeight);
    const sw = Math.max(16, Math.abs(right.x - left.x) * video.videoWidth);
    const sh = Math.max(16, Math.abs(bot.y - top.y) * video.videoHeight);

    try {
      this.lightSampleCtx.drawImage(video, sx, sy, sw, sh, 0, 0, 16, 16);
      const pixels = this.lightSampleCtx.getImageData(0, 0, 16, 16).data;
      let r = 0;
      let g = 0;
      let b = 0;
      const n = pixels.length / 4;
      for (let i = 0; i < pixels.length; i += 4) {
        r += pixels[i];
        g += pixels[i + 1];
        b += pixels[i + 2];
      }
      r /= n * 255;
      g /= n * 255;
      b /= n * 255;

      // Normalize around studio neutral (~0.55 luminance) and clamp softly
      const avg = Math.max(0.15, (r + g + b) / 3);
      const gain = Math.min(1.18, Math.max(0.72, avg / 0.52));
      const tr = Math.min(1.18, Math.max(0.75, (r / avg) * gain));
      const tg = Math.min(1.18, Math.max(0.75, (g / avg) * gain));
      const tb = Math.min(1.18, Math.max(0.75, (b / avg) * gain));

      const tint = this.faceMaterial.uniforms.uCamTint.value as THREE.Vector3;
      tint.lerp(new THREE.Vector3(tr, tg, tb), 0.25);
    } catch {
      // ignore cross-origin or empty frame errors
    }
  }

  captureSnapshotDataUrl(): string {
    return this.canvas.toDataURL('image/png');
  }

  dispose(): void {
    this.videoTexture?.dispose();
    this.portraitTexture?.dispose();
    this.faceGeometry.dispose();
    this.faceMaterial.dispose();
    this.renderer.dispose();
  }
}
