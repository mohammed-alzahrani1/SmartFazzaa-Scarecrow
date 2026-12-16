# SmartFazzaa (the smart scarecrow)

> **Version 2:** the updated release: demo library of photos and videos with demo scenes, and the default model YOLO26s + YOLO Round 2. Version 1 is kept under the `v1` tag.

A live camera detection program for a hackathon project. It detects baboons, birds, people and livestock, and draws a crosshair that follows the target and simulates a water sprayer (a virtual Pan-Tilt). There is no real sprayer; the simulation is software only.

> Arabic version: `README.md`.

## How to run

| System | Command |
|---|---|
| Windows desktop | Double-click `run_smartfazzaa.bat` to open the app. |
| Manually (Windows) | `.venv\Scripts\python.exe smartfazzaa_live.py` |
| macOS / Linux | `./run_smartfazzaa.sh` with Tk installed. Named camera selection is verified on Windows. |

### Desktop interface

- **Camera** lists the video sources Windows sees by their device names. Select a source and click **Start scene**. A Camo hint distinguishes a registered camera source from a detected installation. Connect the phone and click **Refresh cameras** if Camo does not appear or its feed is unavailable.
- **Photos** opens the **Photo library**: cards of hand-picked examples (monkeys, a monkey group, birds, farm animals, a person). Clicking a card runs the real model on the photo and opens a **demo scene**: the same deterrence logic runs on the photo with a virtual clock, with **Skip to** buttons (ultrasonic, sound, light, water, report with its text on screen, left, returned), **Person appears (simulated)**, **Restart** and **Speed** ×1/×2/×4. The detection is real; time and deterrence are simulated, and the scene says so.
- **Video** opens the **Video library**: one card per clip with its title and length. Hovering a card enlarges it slightly and plays a moving preview. Clicking plays the clip with detection, tracking and simulated spray.
- **Other…** (in both libraries and above the scene) opens your files to pick your own photos or clips, which open at once. **Back to library** returns to the cards (and stops a playing clip).
- The library content is in `demo_library/` (not in git). Every item was checked with the default model: the right class is found with no wrong class, and clips have at least 85% correct checked frames. Sources and licenses (CC0, CC BY, CC BY-SA and public domain only) are under **Sources and licenses**. These are hand-picked examples to explain the idea, not an accuracy measure. To rebuild:
  `.\.venv\Scripts\python.exe -B demo_library/tools/build_library.py`
- The **Scene information** panel can be widened or narrowed by dragging the divider next to the picture (220 px to 60% of the width); the last width is kept in the local `ui_settings.json`. The panel and the start screen list the **supported animals**.
- In demo scenes, **Person appears (simulated)** places a real licensed person photo (CC BY 2.0, credited under Sources and licenses) marked SIMULATED; the skip buttons are disabled while that person is shown or when the photo itself contains a person. **Stop** pauses the scene and says so over the picture. Class names and confidence are written on the picture in a readable size, in the interface language.
- Both libraries have a **Try with the camera** button that opens the Camera tab. The video library has 5 real monkey clips from Wikimedia; the rest are labelled "animated photo".
- The model menu now lists only the default model (owner request 2026-12-16). The other models are **hidden, not removed**: put `{"show_all_models": true}` in `ui_settings.json` next to the program to list them again.
- The top buttons switch Arabic/English and light/dark. The results panel shows the model, frame rate during continuous playback, simulated spray state and detection confidence. **Test results** shows the earlier offline YOLOE benchmark separately.
- The desktop model menu offers **YOLOE-26s**, **YOLOv8s-Worldv2 + YOLOv8n**, and **YOLO Round 2** before you start a source. YOLO Round 2 uses the local checkpoint at `training/overnight_round2/training/weights/best.pt` and also labels camel and donkey, but both are out of project scope by the owner's decision (2026-12-16): we do not promise or measure them. The desktop now starts on **YOLO26s pretrained on COCO + YOLO Round 2** (owner decision 2026-12-16); if its local weights are missing it starts on YOLOE-26s. The command-line mode stays on YOLOE-26s.
- Select **YOLOE + Round 2** to try the hybrid on a camera, image or video. It uses Round 2 for primates, YOLOE for general detections, and accepts person detections from either model. Camel and donkey are out of project scope and do not appear in the default option or in this hybrid.
- New menu option: **YOLO26s pretrained on COCO + YOLO Round 2** (Arabic: YOLO26s مدرَّب مسبقاً على COCO + YOLO Round 2). It takes persons, birds and farm animals from the ready-made Ultralytics YOLO26s (not trained by us; weights at `training/overnight_20261216/assets/yolo26s.pt`) and primates from Round 2, with the same merge rule and bird/monkey filter as the YOLOE hybrid. On the 324 test images it matched 183/278 persons, 91/100 monkeys and 74/110 birds. Speed and camera behavior are not yet measured, and it is now the desktop's default model.
- The hybrid filters out monkey detections at confidence 0.40 or below if a bird overlaps at IoU 0.65 or higher, scores at least 0.55, and outscores the monkey by at least 0.15.

Run with the laptop camera or replay a local clip in the diagnostic window:

```powershell
.venv\Scripts\python.exe smartfazzaa_live.py --camera 0
.venv\Scripts\python.exe smartfazzaa_live.py --video "demo.mp4"
```

The commands with a camera or video argument open the diagnostic OpenCV window. Video uses the file's frame rate for simulation timing when it is available. Camera mode uses elapsed time.

Keys in the diagnostic window:
- `q` or `ESC`: quit.
- `s`: save a screenshot (`shot_*.png`).
- `m`: mute or unmute the test sound.

First run on a new Windows machine with a compatible NVIDIA GPU:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

The pinned requirements target the CUDA setup. A CPU-only setup needs CPU-compatible torch and torchvision entries.

## Model

YOLOE-26s uses `weights/yoloe-26s-seg.pt` and `weights/mobileclip2_b.ts`. YOLOv8s-Worldv2 + YOLOv8n uses `yolov8s-worldv2.pt`, `yolov8n.pt`, and `weights/clip/ViT-B-32.pt`. Missing files disable processing for the selected option.

## On-screen statuses

| Status | Meaning |
|---|---|
| `SEARCHING` | No target; the crosshair returns to the centre. |
| `CONFIRMING TARGET...` | The same target needs three consecutive matched detections. |
| `ULTRASONIC WAVES (simulated)` | Stage 1 for a confirmed primate: ultrasonic waves (simulated). |
| `SCARE SOUND (quiet test)` | Stage 2: a scare sound (real, but quiet, for testing). |
| `ANNOYING LIGHT (simulated)` | Stage 3: a soft light flash on the screen (simulated). |
| `TRACKING BABOON` | Baboon confirmed and the stages are ready; the crosshair follows it before spraying. |
| `LOCKED >>> SPRAY <<<` | Stage 4: the crosshair settled on the baboon; the virtual sprayer sprays water (simulated). |
| `ALERT: BABOONS NOT LEAVING (test only)` | An on-screen alert only (test only, not sent to anyone, may be connected to the authorities later). It appears after 5 spray rounds on the first visit and after 2 rounds for a returning group. |
| `BABOONS RETURNED: ALL DETERRENTS` | Baboons came back inside the return window: every deterrent at once, no ladder. |
| `BABOONS DRIVEN AWAY (test only)` | After the baboons were gone for 5 seconds (having stayed at least 1 second, before or after the water) this message shows with a "return window" countdown. |
| `SAFETY STOP: HUMAN` | A **person** appeared: every deterrent stops and the crosshair only follows them. This message is for people only. |
| `RECOGNIZED: DOG` (or HORSE / SHEEP / COW) | A farm animal appeared: only its name is shown, no deterrent, and the spray stays off. |
| `COOLDOWN` | The simulator tracks a confirmed target while waiting between sprays. |
| `RECOGNIZED: BIRD` | A bird appeared: sound and light only, no water. |

## Deterrence stages (simulated, except the quiet test sound)

| Type | Deterrent |
|---|---|
| **Baboon and monkey** (confirmed) | Steps up while it stays: ultrasonic waves, then sound, then light, then water, then an alert. Each of the first three stages lasts 3 seconds; the alert appears after 5 spray rounds. If the baboons are gone for 5 seconds after having stayed at least 1 second (before or after the water), a "driven away" message shows with a return-window countdown (2 minutes for testing, 10 minutes for real use); a group that returns inside it gets every deterrent at once (alert after 2 rounds); one that returns later starts at the first step of the ladder. |
| **Several baboons together** | They are one group with one ladder: each baboon (up to 4) gets its own simulated sprayer and crosshair, and they spray together. A baboon that arrives later joins the group without restarting the ladder and is sprayed at once if the group has reached the water stage. A fifth baboon and beyond only get sound and light. |
| **Birds** | Sound and light only. A bird next to a confirmed baboon also gets sound and light while the baboon keeps its ladder (everything stops if a person or livestock appears). |
| **Person** | No deterrent at all; the safety-stop message is shown. |
| **Dog, horse, sheep, cow** | No deterrent for now (name only). Alone, they stop every deterrent. If a confirmed baboon is in view with them (or the baboon itself got one of these labels by mistake) the deterrents on the baboon go on (decision 2026-12-16); only a person stops everything. Assigning deterrents to them is future work. |
| **Other animals** (wild boar, fox, ...) | Not supported yet. |

- The sound is the only real element: a tone generated inside the program and played through the device speaker.
- **Note: this sound is for testing only and is deliberately quiet, with a mute button** (the "Mute sound" button in the window, or the `m` key in the diagnostic window).
- Ultrasonic waves, light, water and the report are simulated on screen. The report is only a message; it is not sent to anyone.
- The flash is below 3 pulses per second and soft.
- Stage durations, sound volume and flash rate are at the top of `smartfazzaa_deterrence.py`.
- **Future work:** a volume control, louder sounds that really drive animals away, connecting the report to the responsible authorities so it is actually sent, per-animal deterrents (sound, water or other), and real hardware for light, waves and spraying.

## Important settings (top of `smartfazzaa_live.py`)

| Setting | What it does |
|---|---|
| `CAMERA_INDEX` | Default number for the diagnostic command-line mode. The desktop chooses the actual camera by name. |
| `CONF_BABOON` | Minimum confidence for primate detections (0.12). |
| `YOLOE_IMAGE_SIZE` | YOLOE model input size (512). |
| `CONF_GENERAL` | Minimum confidence for people and livestock (0.40). |
| `CONF_BIRD` | Minimum confidence for birds (0.30, trial value to be measured later). |
| `MAX_SPRAYERS` | Simulated sprayers (one per baboon) that work together as one group (4). |
| `DRIVEN_AWAY_SECONDS`, `RETURN_MEMORY_SECONDS` | Seconds without baboons before the "driven away" message (5), and the return window (120 for testing, 600 for real use). In `smartfazzaa_deterrence.py`. |
| `ALERT_AFTER_ROUNDS_FIRST`, `ALERT_AFTER_ROUNDS_RETURN` | Spray rounds before the alert: first visit (5), returning group (2). |
| `FOV_H`, `FOV_V` | Camera field of view in degrees, used to compute PAN and TILT values. |
| `TURRET_SPEED` | Crosshair smoothing factor (0.40, on a scale from 0 to 1). |
| `LOCK_RADIUS` | Radius of the lock zone in pixels. |
| `LOCK_FRAMES` | Consecutive frames inside the zone before spraying. |
| `SPRAY_SECONDS` | Duration of one spray, in seconds. |
| `CONFIRM_FRAMES` | Consecutive matches needed for the same target (3 by default). |
| `COOLDOWN_SECONDS` | Minimum wait after the end or cancellation of a simulated spray (2 s). |

The simulator cancels an active spray on target loss, target change, ambiguous overlap, loss of lock, or detection of a protected class.

## Repeat the checks

```powershell
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.venv\Scripts\python.exe -B benchmark_smartfazzaa.py
```

The benchmark measures YOLOE on local inputs. Add `--include-baseline` only when rerunning the archived comparison with both old weights present. The sample filenames and sources are in the project log.

## Quick test
Show a picture of a baboon (printed or on a phone) to the camera: a `baboon` box appears, the crosshair moves toward it, then the stages run in order (waves, sound, light) and `SPRAY` appears after about 9 seconds. If your face appears, `SAFETY STOP: HUMAN` shows, every deterrent stops, and the crosshair follows you.

## Current state notes
- Detection runs on the RTX 4060 GPU (CUDA build of torch).
- **Historical live speed with the retired baseline** (camera, detection and drawing): **23.5 FPS** on the phone camera (1280x720) and **26.1 FPS** on the laptop webcam (640x480). Live desktop FPS varies by input and has not been benchmarked yet.
- **Conditions for this speed:** laptop plugged in, Windows **Energy saver OFF** (it was the main cause of the slowness), and Power mode **Best Performance**. On battery below 30% the saver turns back on and slows the program.
- **Current weak point:** recognition accuracy. YOLOE recognized the single olive baboon after input tuning, but labelled the separate chacma-baboon family photo as sheep. Improving accuracy on varied footage is the next phase.
- If the camera does not open: close any app that uses it (for example OBS or video calls), then start the program again.
- On a new machine: read the header of `requirements.txt` first; it explains how to install torch for an NVIDIA GPU.
- Ultrasonic sound, animal sounds, flashes and reporting to the authorities are future stages and are not implemented yet.

## Saved versions
- The baseline before improvement work is saved with the tag **`v1-baseline`** in a **private** GitHub repository named `SmartFazzaa`.
- To go back to it: `git checkout v1-baseline` (look only).
- Model weights, `.venv` and `weights/` are ignored. Obtain the YOLOE checkpoint and encoder listed in the project log when setting up a new machine. A clean install has not been tested.

## Important project files

| File | Purpose |
|---|---|
| `smartfazzaa_live.py` | Main program |
| `smartfazzaa_ui.py` | Desktop interface and source playback |
| `smartfazzaa_cameras.py` | Actual camera discovery and Camo availability checks |
| `test_camera.py` | Camera test |
| `requirements.txt` | Libraries with exact versions |
| `README.md` | This file in Arabic |

