# VoiceFace Studio

A voice-controlled real-time webcam face-replacement project shipping **both tracks** in one repository:

- **Track 1 (Root — Live on GitHub Pages)**: Zero-install browser studio powered by **MediaPipe Face Landmarker**, **Three.js**, **Web Speech / fal.ai Whisper**, and **FLUX.1 [schnell]**.
- **Track 2 ([`local-gpu/`](local-gpu/README.md))**: Photorealistic full-head local neural portrait animation powered by **FasterLivePortrait**, **async Whisper voice control**, **FLUX.1 [schnell]**, and **`pyvirtualcam`** (OBS Virtual Camera for Zoom/Discord/Meet).

## Features

- **100% On-Device Face Tracking**: Uses `@mediapipe/tasks-vision` (`FaceLandmarker`) in WebAssembly/GPU mode to track 478 3D facial & iris landmarks and 52 ARKit blendshapes with zero server round-trips for camera frames.
- **Anatomically Accurate Tracking + One Euro Smoothing**: Runs inference on the unmirrored video element (so `*Left` / `*Right` blendshapes stay accurate) and flips only the final WebGL stage. Adaptive One Euro filters eliminate webcam jitter while preserving sharp blinks and speech.
- **7 Built-in Free Presets (3D Accessories + Custom Shaders)**:
  1. Original Camera (Passthrough)
  2. Cyberpunk Samurai (neon visor shader + 3D kabuto crest & horns)
  3. Pirate Cat (feline markings + 3D cat ears + captain hat)
  4. Ice Wizard (frost shimmer shader + floating crystalline crown)
  5. Golden Pharaoh (metallic specular shader + royal crest)
  6. Neon Kitsune (porcelain fox mask + 3D fox ears + orbiting spirit orbs)
  7. Retro Hologram (scanline shader + spinning HUD halo)
- **Voice-Controlled "Any Character" Mode (BYOK + Local Cache)**:
  - Push-to-Talk (`Space` or button) and optional wake-phrase listening (`"Hey Filter, turn me into a steampunk owl"`).
  - Probes on-device `SpeechRecognition` (`processLocally = true`) where supported and falls back cleanly to standard Web Speech API or the inline text command bar.
  - Checks **IndexedDB** first for instant `$0` repeat switches; on a cache miss, calls **FLUX.1 [schnell]** asynchronously via your own **fal.ai API key** (stored strictly in browser `localStorage`) or a custom proxy endpoint without freezing the live video loop.
  - Runs one-shot MediaPipe landmark detection on generated or uploaded portraits to align eyes, nose, and lips pixel-for-pixel onto your live 3D face mesh.
  - Includes **+ Upload Portrait** to wrap any local image onto your live face for free.
- **OBS Virtual Camera Clean Feed**: Press `H` (or open with `?clean=1`) to hide all UI chrome for capturing inside OBS Studio -> Zoom, Discord, Teams, or Google Meet.

## Quick Start (Local Development)

```bash
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome, Edge, Safari, or Firefox (webcam access requires `localhost` or `HTTPS`).

## Deploying Live to GitHub Pages

No model weights are committed to Git or Git LFS—MediaPipe WASM and `face_landmarker.task` load dynamically from official CDNs so your repository stays lean and well under GitHub limits.

1. Create a new public GitHub repository (e.g. `voice-face-filter`).
2. Push this project to the `main` branch:
   ```bash
   git remote add origin https://github.com/<your-username>/voice-face-filter.git
   git branch -M main
   git push -u origin main
   ```
3. In your repository on GitHub, go to **Settings → Pages**:
   - Under **Build and deployment → Source**, choose **GitHub Actions**.
   - Check **Enforce HTTPS** (required for `navigator.mediaDevices.getUserMedia()`).
4. The included [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) workflow automatically builds `dist/` and deploys to `https://<your-username>.github.io/voice-face-filter/`.

## Using Your Filter in Zoom, Discord, or Google Meet (OBS)

1. Open your live app and press **`H`** (or click **OBS Clean Feed**, or visit `?clean=1`).
2. In **OBS Studio**, add a **Window Capture** (or **Browser Source**).
3. Click **Start Virtual Camera** in OBS *before* launching Zoom, Discord, Teams, or Google Meet.
4. Select **OBS Virtual Camera** as your video input (and keep your normal microphone selected separately).

## API Key Security (BYOK)

Never commit API keys to this repository. Your fal.ai key (or custom proxy URL) is entered directly in the **AI Studio** tab and stored solely in your local browser's `localStorage`. If you want to host a public demo using your own key, deploy a locked-down Cloudflare Worker proxy with strict `Origin` CORS checking and per-IP rate limiting, then paste the Worker URL into **Provider Mode → Custom Proxy URL**.

## Upstream Licenses & Attribution

| Component | License | Notes |
| --- | --- | --- |
| VoiceFace Studio (this repo) | MIT | Source code in `src/` |
| Three.js | MIT | 3D WebGL rendering engine |
| MediaPipe Face Landmarker (`@mediapipe/tasks-vision`) | Apache-2.0 / Google SDK | Loaded dynamically from CDN; performs no biometric identification |
| FLUX.1 [schnell] (via optional BYOK API) | Apache-2.0 | Optional user-supplied cloud inference |

## Responsible & Educational Use

This project is intended for personal creative expression, live-streaming avatars, and educational exploration of browser computer vision and WebGL. AI portrait prompts are biased toward stylized fictional characters. Do not use this tool for deceptive impersonation or non-consensual likeness replication.
