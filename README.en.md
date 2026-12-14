# SmartFazzaa (the smart scarecrow)

A live camera detection program for a hackathon project. It detects baboons, birds, people and livestock, and draws a crosshair that follows the target and simulates a water sprayer (a virtual Pan-Tilt). There is no real sprayer; the simulation is software only.


## How to run

| System | Command |
|---|---|
| Windows desktop | Double-click `run_smartfazzaa.bat` to open the app. |
| Manually (Windows) | `.venv\Scripts\python.exe smartfazzaa_live.py` |
| macOS / Linux | `./run_smartfazzaa.sh` with Tk installed. Named camera selection is verified on Windows. |

### Desktop interface

- **Camera** lists the video sources Windows sees by their device names. Select a source and click **Start scene**. A Camo hint distinguishes a registered camera source from a detected installation. Connect the phone and click **Refresh cameras** if Camo does not appear or its feed is unavailable.
- **Photos** analyzes images from your device without opening a camera or starting the spray simulation. Select one or more files, click **Start scene**, and use **Previous** or **Next** to analyze the other photos.
- **Video** replays a local clip with tracking and simulated spray. **Play sample** opens the local test clip when the clip is present.
- The top buttons switch Arabic/English and light/dark. The results panel shows the model, frame rate during continuous playback, simulated spray state and detection confidence. **Test results** shows the earlier offline YOLOE benchmark separately.
- The desktop model menu offers **YOLOE-26s** and **YOLOv8s-Worldv2 + YOLOv8n** before you start a source. The desktop starts on YOLOE-26s, and the command-line mode uses it.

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
| `REPORT SENT (simulated)` | Stage 5: a report message to the authorities, on screen only (simulated, not sent). |
| `SAFETY STOP: HUMAN` | A **person** appeared: every deterrent stops and the crosshair only follows them. This message is for people only. |
| `RECOGNIZED: DOG` (or HORSE / SHEEP / COW) | A farm animal appeared: only its name is shown, no deterrent, and the spray stays off. |
| `COOLDOWN` | The simulator tracks a confirmed target while waiting between sprays. |
| `RECOGNIZED: BIRD` | A bird appeared: sound and light only, no water. |

## Deterrence stages (simulated, except the quiet test sound)

| Type | Deterrent |
|---|---|
| **Baboon and monkey** (confirmed) | Steps up while it stays: ultrasonic waves, then sound, then light, then water, then a report. Each of the first three stages lasts 3 seconds; the report appears after two sprays. |
| **Birds** | Sound and light only. |
| **Person** | No deterrent at all; the safety-stop message is shown. |
| **Dog, horse, sheep, cow** | No deterrent for now (name only); all deterrents stop when they are in view to protect them. Assigning deterrents to them is future work. |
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
| `CONF_GENERAL` | Minimum confidence for birds, people and livestock (0.40). |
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

The benchmark measures YOLOE on local inputs. Add `--include-baseline` only when rerunning the archived comparison with both old weights present.

## Quick test
Show a picture of a baboon (printed or on a phone) to the camera: a `baboon` box appears, the crosshair moves toward it, then the stages run in order (waves, sound, light) and `SPRAY` appears after about 9 seconds. If your face appears, `SAFETY STOP: HUMAN` shows, every deterrent stops, and the crosshair follows you.

## Current state notes
- Detection runs on the RTX 4060 GPU (CUDA build of torch).
- **Historical live speed with the retired baseline** (camera, detection and drawing): **23.5 FPS** on the phone camera (1280x720) and **26.1 FPS** on the laptop webcam (640x480). Live desktop FPS varies by input and has not been benchmarked yet.
- **Conditions for this speed:** laptop plugged in, Windows **Energy saver OFF** (it was the main cause of the slowness), and Power mode **Best Performance**. On battery below 30% the saver turns back on and slows the program.
- **Current weak point:** recognition accuracy. YOLOE recognized the single olive baboon after input tuning, but labelled the separate chacma-baboon family photo as sheep. Improving accuracy on varied footage is the next phase.
- If the camera does not open: close any app that uses it (for example OBS or video calls), then start the program again.
- On a new machine: read the header of `requirements.txt` first; it explains how to install torch for an NVIDIA GPU.


## Important project files

| File | Purpose |
|---|---|
| `smartfazzaa_live.py` | Main program |
| `smartfazzaa_ui.py` | Desktop interface and source playback |
| `smartfazzaa_cameras.py` | Actual camera discovery and Camo availability checks |
| `test_camera.py` | Camera test |
| `requirements.txt` | Libraries with exact versions |
| `README.md` | This file in Arabic |

- Model weights and `.venv` are not included. Download the YOLOE-26s model (`yoloe-26s-seg.pt`) and `mobileclip2_b.ts` from Ultralytics and put them in a `weights/` folder. A clean install has not been tested.
- Sounds, lights, ultrasonic waves and the report are **simulated** for now (the sound is a quiet test tone). Real hardware and sending the report to the authorities are future work.

> النسخة العربية: `README.md`.
