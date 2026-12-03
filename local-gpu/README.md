# VoiceFace Studio — Track 2: Local Neural GPU Engine

True **Higgsfield-style photorealistic full-head neural portrait animation** running locally on your machine using **FasterLivePortrait** (implicit-keypoint portrait animation) + **async Whisper voice control** + **FLUX.1 [schnell]** portrait generation + **`pyvirtualcam`** virtual webcam output.

Unlike the zero-install browser UV mask (Track 1), this neural engine animates the entire generated portrait—hair, head pose, eye gaze, blinking, and natural lip movement—live from your webcam.

## Architecture (Generate-Once, Animate-Live)

1. **Real-Time Render Loop (`app.py` + `engine.py`)**: Runs `FasterLivePortrait` continuously on your webcam feed without ever blocking for speech or network I/O. New characters hot-swap atomically with a 6-frame cross-fade.
2. **Async Voice & Portrait Thread (`voice_worker.py` + `portrait_gen.py`)**: Press **`V`** (or **`Space`**) in the video window—or type any character in your terminal—to transcribe speech (`pywhispercpp` on Apple Silicon / `faster-whisper` on NVIDIA CUDA / `fal-ai/wizper` automatic cloud fallback), check `./character_cache/` (`$0` instant repeat switches), and on a cache miss fetch a fresh studio portrait from **FLUX.1 [schnell]** (`~$0.003`/image).
3. **Virtual Camera Output (`--virtual-cam`)**: Streams every rendered BGR frame via `pyvirtualcam` straight into Zoom, Discord, Microsoft Teams, or Google Meet.

## Quick Start (Unified Webpage Mode — Recommended!)

Instead of opening a separate desktop window, run `server.py` and open the **VoiceFace Studio webpage** (`npm run dev` or your live GitHub Pages URL). The webpage auto-connects to `http://127.0.0.1:8765`, streams the photorealistic neural feed directly inside the studio stage, and routes your Push-to-Talk voice & text commands straight to the neural engine:

```bash
cd local-gpu
source .venv/bin/activate
python server.py --character "barack obama"
```

- Uses **`--engine faceswap`** (`inswapper_128.onnx` + `buffalo_l` on Apple Silicon CoreML) by default for fast real-time photorealistic face replacement on Mac.
- Pass **`--engine liveportrait`** if you have an NVIDIA CUDA/TensorRT GPU and want full-head portrait animation.
- Pass **`--virtual-cam`** to also stream straight into OBS Virtual Camera (Zoom / Discord / Meet).

## Standalone Desktop Setup (macOS Apple Silicon)

```bash
cd local-gpu
chmod +x setup_macos.sh
./setup_macos.sh
```

1. Open `local-gpu/.env` and paste your `FAL_KEY` (same key from fal.ai).
2. Activate the environment and start:
   ```bash
   source .venv/bin/activate
   python app.py --character "barack obama"
   ```
3. Controls while running:
   - **`V`** or **`Space`** — Push-to-Talk voice command (speak `"turn me into a cyberpunk samurai"`, `"pirate cat"`, etc.)
   - **Type in terminal + Enter** — Switch or generate any character by text
   - **`R`** — Recalibrate neutral head pose
   - **`N`** — Cycle through locally cached portraits (`$0`)
   - **`0`** — Reset to raw webcam
   - **`H`** — Hide HUD overlay
   - **`Q`** — Quit

*(Want local offline Whisper on Apple Silicon with zero cloud speech calls? Run `pip install pywhispercpp` inside `.venv` — `voice_worker.py` will auto-detect it!)*

## Streaming to Zoom, Discord, or Google Meet (`--virtual-cam`)

### macOS 13+ (Required One-Time OBS Registration)
1. Install **OBS Studio 30+**.
2. Open OBS once → click **Start Virtual Camera** → click **Stop Virtual Camera** → approve the Camera Extension in **macOS System Settings → Privacy & Security** → quit OBS.
3. Run:
   ```bash
   python app.py --virtual-cam --character "barack obama"
   ```
4. Select **OBS Virtual Camera** in Zoom, Discord, Teams, or Google Meet.

### NVIDIA RTX GPUs (Linux / Windows — 30+ FPS with TensorRT)
For maximum 30+ FPS TensorRT speed on NVIDIA GPUs (TensorRT 8.x), you can use the prebuilt Docker image `shaoguo/faster_liveportrait:v3` or install TensorRT 8.x alongside `FasterLivePortrait` (`configs/trt_infer.yaml` is auto-selected when TensorRT is detected).

- **Windows Virtual Camera**: Install OBS Studio (`--vcam-backend obs`) or Unity Capture (`--vcam-backend unitycapture`).
- **Linux Virtual Camera**:
  ```bash
  sudo apt install v4l2loopback-dkms
  sudo modprobe v4l2loopback devices=1
  python app.py --virtual-cam --vcam-backend v4l2loopback
  ```

## Animal Characters Mode

To animate stylized animals (cats, owls, lions, dogs) with FasterLivePortrait's Animal v1.1 ONNX models:
```bash
python download_models.py --include-animal
python app.py --animal --character "pirate cat"
```

## Licensing & Responsible Use

- **Model weights are never committed to Git or Git LFS**; `download_models.py` fetches them from Hugging Face Hub into gitignored folders.
- **Important Upstream License Catch**: While LivePortrait's own code and weights are MIT-licensed and FLUX.1 [schnell] is Apache-2.0, FasterLivePortrait's default face cropper uses **InsightFace (`buffalo_l`)**, which is restricted to **non-commercial research / personal use only**. Additionally, `pyvirtualcam` is **GPLv2**. Review all upstream licenses before commercial redistribution.
- Intended for personal creative exploration, streaming avatars, and education. Do not use for deceptive impersonation.
