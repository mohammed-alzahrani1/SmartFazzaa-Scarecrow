r"""
SmartFazzaa (الفزّاعة الذكية) - كشف حي من الكاميرا + علامة تصويب تتبع القرد
(محاكاة برمجية لرشاش ماء موجَّه: Pan-Tilt افتراضي)

التشغيل على اللابتوب:
    .venv\Scripts\python.exe smartfazzaa_live.py

مفاتيح:
    q أو ESC  : خروج
    s         : حفظ لقطة شاشة
    m         : كتم الصوت التجريبي (هادئ عمداً، للاختبار فقط)
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

import smartfazzaa_deterrence as deterrence
from smartfazzaa_deterrence import DeterrenceLadder, SoundPlayer

# ========================= الإعدادات =========================
CAMERA_INDEX = 1                 # 0 = كاميرا اللابتوب، 1 = كاميرا خارجية (حالياً: الجوال عبر Camo)
BABOON_WEIGHTS = "best.pt"       # نموذج البابون المدرَّب (ضعه بجانب الملف)
GENERAL_WEIGHTS = "yolov8n.pt"   # النموذج الأصلي: طيور + إنسان + ماشية

CONF_BABOON = 0.12               # أقل ثقة لقبول كشف البابون
CONF_GENERAL = 0.40              # أقل ثقة للطيور والإنسان والماشية

FOV_H, FOV_V = 60.0, 40.0        # زاوية رؤية الكاميرا التقريبية (درجات)
TURRET_SPEED = 0.40              # سرعة دوران الرشاش الافتراضي (0 بطيء .. 1 فوري)
LOCK_RADIUS = 30                 # نصف قطر منطقة الإقفال بالبكسل
LOCK_FRAMES = 8                  # إطارات متتالية داخل المنطقة قبل الرش
SPRAY_SECONDS = 1.2              # مدة الرشة الواحدة
COOLDOWN_SECONDS = 2.0            # انتظار بعد انتهاء أو إلغاء الرش
CONFIRM_FRAMES = 3                # نفس الهدف في ثلاثة إطارات متتالية
TARGET_MATCH_IOU = 0.25
DUPLICATE_IOU = 0.65

# فئات COCO في النموذج الأصلي
PERSON = 0
BIRD = 14
LIVESTOCK = {16: "dog", 17: "horse", 18: "sheep", 19: "cow"}
GENERAL_CLASSES = [PERSON, BIRD, *LIVESTOCK.keys()]
GENERAL_LABELS = ("person", "bird", *LIVESTOCK.values())
PRIMATE_LABELS = ("baboon", "monkey")
YOLOE_LABELS = (*GENERAL_LABELS, *PRIMATE_LABELS)
YOLOE_WEIGHTS = Path(__file__).resolve().parent / "weights" / "yoloe-26s-seg.pt"
WORLD_WEIGHTS = YOLOE_WEIGHTS.parent.parent / "yolov8s-worldv2.pt"
COCO_WEIGHTS = WORLD_WEIGHTS.with_name(GENERAL_WEIGHTS)
WORLD_ENCODER = YOLOE_WEIGHTS.parent / "clip" / "ViT-B-32.pt"
YOLOE_IMAGE_SIZE = 512

# الألوان (BGR)
RED = (40, 40, 230)
YELLOW = (0, 215, 255)
GREEN = (60, 200, 60)
CYAN = (230, 200, 0)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 255)
BLUE = (255, 140, 30)
STATUS_DISPLAY = {
    "safety": ("SAFETY STOP: HUMAN", GREEN),
    "animal": ("RECOGNIZED", CYAN),          # the animal name is appended by the caller
    "spray": ("LOCKED  >>> SPRAY <<<", RED),
    "cooldown": ("COOLDOWN", YELLOW),
    "tracking": ("TRACKING BABOON", ORANGE),
    "ultrasonic": ("ULTRASONIC WAVES (simulated)", ORANGE),
    "sound": ("SCARE SOUND (quiet test)", ORANGE),
    "light": ("ANNOYING LIGHT (simulated)", ORANGE),
    "report": ("REPORT SENT (simulated)", RED),
    "confirming": ("CONFIRMING TARGET...", YELLOW),
    "birds": ("RECOGNIZED: BIRD", YELLOW),
    "searching": ("SEARCHING", WHITE),
    "photo": ("IMAGE ANALYZED", WHITE),
}
# Text shown on the video for each active deterrent (everything except the sound is simulated).
ACTION_BANNERS = {
    "ultrasonic": "ULTRASONIC WAVES (simulated)",
    "sound": "SCARE SOUND (quiet test, M = mute)",
    "light": "ANNOYING LIGHT (simulated)",
    "report": "REPORT TO AUTHORITIES (simulated, not sent)",
}


# ========================= تحميل النماذج =========================
def load_baboon_model():
    """إن وُجد نموذج مدرَّب يُستخدم؛ وإلا YOLO-World بكتابة الاسم (بدون تدريب)."""
    if Path(BABOON_WEIGHTS).exists():
        model = YOLO(BABOON_WEIGHTS)
        if not any(name in PRIMATE_LABELS for name in model.names.values()):
            raise SystemExit("best.pt must have a class named baboon or monkey.")
        return model, "TRAINED MODEL"
    return load_world_baboon_model(), "YOLO-WORLD (zero-shot)"


def load_world_baboon_model():
    from ultralytics import YOLOWorld
    model = YOLOWorld(str(WORLD_WEIGHTS))
    model.set_classes(list(PRIMATE_LABELS))
    return model


def detect(model, frame, conf, classes=None, imgsz=640):
    """يعيد قائمة: (x1, y1, x2, y2, conf, cls_id, name)"""
    res = model(frame, conf=conf, classes=classes, imgsz=imgsz, verbose=False)[0]
    boxes = res.boxes.cpu()
    return [
        (*coords, score, int(cls), res.names[int(cls)])
        for coords, score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
    ]


def load_detector(backend, yoloe_image_size=YOLOE_IMAGE_SIZE):
    if backend == "yoloe":
        from ultralytics import YOLOE

        encoder = YOLOE_WEIGHTS.with_name("mobileclip2_b.ts")
        if not YOLOE_WEIGHTS.is_file() or not encoder.is_file():
            raise SystemExit("YOLOE requires weights/yoloe-26s-seg.pt and weights/mobileclip2_b.ts.")
        model = YOLOE(str(YOLOE_WEIGHTS))
        # Resolve the local MobileCLIP asset without changing Ultralytics settings.
        original_dir = Path.cwd()
        try:
            os.chdir(YOLOE_WEIGHTS.parent)
            model.set_classes(list(YOLOE_LABELS))
        finally:
            os.chdir(original_dir)

        def predict(frame):
            detections = detect(model, frame, min(CONF_BABOON, CONF_GENERAL), imgsz=yoloe_image_size)
            primates = [d for d in detections if d[6] in PRIMATE_LABELS and d[4] >= CONF_BABOON]
            general = [d for d in detections if d[6] in GENERAL_LABELS and d[4] >= CONF_GENERAL]
            return primates, general

        return predict, "YOLOE-26s (experimental)"

    if backend == "world_pair":
        if not all(path.is_file() for path in (WORLD_WEIGHTS, COCO_WEIGHTS, WORLD_ENCODER)):
            raise SystemExit("YOLOv8s-Worldv2 + YOLOv8n requires both checkpoints and weights/clip/ViT-B-32.pt.")
        baboon_model, mode = load_world_baboon_model(), "YOLOv8s-Worldv2 + YOLOv8n"
        general_model = YOLO(str(COCO_WEIGHTS))
    else:
        baboon_model, mode = load_baboon_model()
        general_model = YOLO(GENERAL_WEIGHTS)

    def predict(frame):
        primates = detect(baboon_model, frame, CONF_BABOON)
        general = detect(general_model, frame, CONF_GENERAL, GENERAL_CLASSES)
        return [d for d in primates if d[6] in PRIMATE_LABELS], general

    return predict, mode


def box_area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = box_area(a) + box_area(b) - overlap
    return overlap / union if union > 0 else 0.0


def unique_primates(detections):
    kept = []
    for det in sorted(detections, key=lambda item: item[4], reverse=True):
        if not any(det[6] != old[6] and box_iou(det, old) >= DUPLICATE_IOU for old in kept):
            kept.append(det)
    return kept


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


class SprayerSimulation:
    def __init__(self, width, height, ladder=None):
        # ladder=None keeps the plain behaviour (water as soon as the target is locked).
        # The apps pass a DeterrenceLadder through new_simulation().
        self.ladder = ladder
        self.rest = np.array([width / 2, height / 2])
        self.aim = self.rest.copy()
        self.target = None
        self.confirm_count = 0
        self.lock_count = 0
        self.spray_until = 0.0
        self.next_spray = 0.0
        self.sprays = 0

    def cancel_spray(self, now):
        if now < self.spray_until:
            self.next_spray = now + COOLDOWN_SECONDS
        self.spray_until = 0.0
        self.lock_count = 0

    @property
    def actions(self):
        return self.ladder.actions if self.ladder else ()

    @property
    def stage(self):
        return self.ladder.stage if self.ladder else None

    def update(self, primates, blockers, now, birds=()):
        matches = [d for d in primates if self.target is not None and box_iou(self.target, d) >= TARGET_MATCH_IOU]
        same_target = not blockers and len(matches) == 1
        if same_target:
            self.target = matches[0]
            self.confirm_count += 1
        else:
            self.cancel_spray(now)
            self.target = None if blockers or len(matches) > 1 else max(primates, key=box_area, default=None)
            self.confirm_count = int(self.target is not None)

        water_ok = True
        if self.ladder is not None:
            confirmed = self.target is not None and self.confirm_count >= CONFIRM_FRAMES
            self.ladder.update(now, confirmed and not blockers, bool(birds), bool(blockers))
            water_ok = self.ladder.water_allowed

        if blockers:
            self.aim += (box_center(max(blockers, key=box_area)) - self.aim) * TURRET_SPEED
        elif self.confirm_count < CONFIRM_FRAMES:
            self.aim += (self.rest - self.aim) * 0.05
        else:
            center = box_center(self.target)
            self.aim += (center - self.aim) * TURRET_SPEED
            if np.linalg.norm(center - self.aim) >= LOCK_RADIUS:
                self.cancel_spray(now)
            elif now >= self.next_spray and water_ok:
                self.lock_count += 1
                if self.lock_count >= LOCK_FRAMES:
                    self.spray_until = now + SPRAY_SECONDS
                    self.next_spray = self.spray_until + COOLDOWN_SECONDS
                    self.sprays += 1
                    if self.ladder is not None:
                        self.ladder.sprays += 1
                    self.lock_count = 0
        return now < self.spray_until


def new_simulation(width, height):
    """The simulation used by the apps: spray only after the earlier deterrent stages."""
    return SprayerSimulation(width, height, DeterrenceLadder())


# ========================= الرسم =========================
def draw_box(img, det, color, label):
    x1, y1, x2, y2 = map(int, det[:4])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {det[4]:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(img, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_crosshair(img, p, color, thick):
    x, y = int(p[0]), int(p[1])
    cv2.circle(img, (x, y), 26, color, thick)
    cv2.circle(img, (x, y), 4, color, -1)
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        cv2.line(img, (x + dx * 12, y + dy * 12), (x + dx * 40, y + dy * 40), color, thick)


def draw_spray(img, nozzle, aim, t):
    overlay = img.copy()
    cv2.line(overlay, nozzle, (int(aim[0]), int(aim[1])), BLUE, 14)
    rng = np.random.default_rng(int(t * 30))
    for _ in range(25):
        off = rng.normal(0, 18, 2)
        cv2.circle(overlay, (int(aim[0] + off[0]), int(aim[1] + off[1])), 3, BLUE, -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)


def draw_hud(img, lines, status, status_color):
    pad, lh = 10, 24
    h = pad * 2 + lh * (len(lines) + 1)
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (360, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.putText(img, status, (pad, pad + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    for i, line in enumerate(lines, start=1):
        cv2.putText(img, line, (pad, pad + 18 + i * lh),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)


def draw_deterrents(img, actions, now):
    """Simulated light flash and one banner line per active deterrent (bottom of the video)."""
    if "light" in actions and deterrence.flash_on(now):
        white = np.full_like(img, 255)
        cv2.addWeighted(white, deterrence.FLASH_STRENGTH, img, 1 - deterrence.FLASH_STRENGTH, 0, img)
    height = img.shape[0]
    lines = [ACTION_BANNERS[name] for name in ("ultrasonic", "sound", "light", "report") if name in actions]
    for i, text in enumerate(reversed(lines)):
        y = height - 12 - i * 26
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (6, y - th - 6), (14 + tw, y + 6), (0, 0, 0), -1)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ORANGE, 1)


# The desktop and the diagnostic window share detection, drawing and the simulation.
@dataclass(frozen=True)
class FrameResult:
    status: str
    detections: tuple
    spraying: bool = False
    sprays: int = 0
    pan: float = 0.0
    tilt: float = 0.0
    actions: tuple = ()      # deterrents active now: ultrasonic, sound, light, water, report


def fit_still_image(image, size=(1280, 720), scale=1.0):
    """Fit a still image without stretching it, using the benchmark framing."""
    width, height = size
    h, w = image.shape[:2]
    ratio = min(width / w, height / h) * scale
    patch = cv2.resize(image, (max(1, round(w * ratio)), max(1, round(h * ratio))))
    h, w = patch.shape[:2]
    x, y = (width - w) // 2, (height - h) // 2
    frame = np.full((height, width, 3), 114, dtype=np.uint8)
    region = np.s_[y:y + h, x:x + w]
    frame[region] = patch
    return frame, region


def analyze_frame(frame, predict, simulation=None, now=0.0):
    primates, general = predict(frame)
    primates = unique_primates(primates)
    people = [d for d in general if d[6] == "person"]
    birds = [d for d in general if d[6] == "bird"]
    livestock = [d for d in general if d[6] in LIVESTOCK.values()]
    blockers = people + livestock

    for group, color in ((primates, RED), (birds, YELLOW), (people, GREEN), (livestock, CYAN)):
        for det in group:
            draw_box(frame, det, color, det[6])

    detections = tuple(sorted(primates + birds + blockers, key=lambda item: item[4], reverse=True))
    if simulation is None:
        return FrameResult("photo", detections)

    spraying = simulation.update(primates, blockers, now, birds)
    target, aim = simulation.target, simulation.aim
    confirmed = simulation.confirm_count >= CONFIRM_FRAMES
    if people:
        status = "safety"            # the safety-stop wording is only for people
    elif livestock:
        status = "animal"            # farm animals: the name only, no deterrent
    elif spraying:
        status = "spray"
    elif confirmed and now < simulation.next_spray:
        status = "cooldown"
    elif confirmed and simulation.stage in ("ultrasonic", "sound", "light", "report"):
        status = simulation.stage
    elif confirmed:
        status = "tracking"
    elif target is not None:
        status = "confirming"
    elif birds:
        status = "birds"
    else:
        status = "searching"

    height, width = frame.shape[:2]
    if confirmed:
        center = tuple(map(int, box_center(target)))
        cv2.line(frame, tuple(map(int, aim)), center, ORANGE, 1)
    if spraying:
        draw_spray(frame, (width // 2, height - 5), aim, now)
    cross_color = RED if spraying else ORANGE if confirmed else WHITE
    draw_crosshair(frame, aim, cross_color, 3 if spraying else 2)

    if simulation.lock_count > 0:
        fraction = simulation.lock_count / LOCK_FRAMES
        x, y = int(aim[0]) - 30, int(aim[1]) + 48
        cv2.rectangle(frame, (x, y), (x + 60, y + 8), WHITE, 1)
        cv2.rectangle(frame, (x, y), (x + int(60 * fraction), y + 8), RED, -1)

    actions = tuple(simulation.actions) + (("water",) if spraying else ())
    draw_deterrents(frame, actions, now)

    pan = (aim[0] - width / 2) / width * FOV_H
    tilt = -(aim[1] - height / 2) / height * FOV_V
    return FrameResult(status, detections, spraying, simulation.sprays, pan, tilt, actions)


# ========================= الحلقة الرئيسية =========================
def run_video(cap, source, predict, mode, sound=None):
    """Diagnostic window. `sound` is an optional SoundPlayer (quiet test sound; key M mutes)."""
    ok, frame = cap.read()
    if not ok:
        if isinstance(source, int):
            raise SystemExit(f"تعذر قراءة الكاميرا {source}. جرّب --camera 0 أو --camera 1.")
        raise SystemExit(f"تعذر قراءة الفيديو: {source}")

    height, width = frame.shape[:2]
    simulation = new_simulation(width, height)
    fps, previous_time = 0.0, time.monotonic()
    video_fps = cap.get(cv2.CAP_PROP_FPS) if isinstance(source, str) else 0.0
    frame_index = 0
    while ok:
        if frame.shape[:2] != (height, width):
            height, width = frame.shape[:2]
            simulation = new_simulation(width, height)
        wall_time = time.monotonic()
        now = frame_index / video_fps if video_fps > 0 else wall_time
        frame_index += 1
        previous_sprays = simulation.sprays
        result = analyze_frame(frame, predict, simulation, now)
        if result.sprays != previous_sprays:
            print(f"[{time.strftime('%H:%M:%S')}] رش افتراضي رقم {result.sprays}")
        status, color = STATUS_DISPLAY[result.status]
        if result.status == "animal":
            names = sorted({d[6] for d in result.detections if d[6] in LIVESTOCK.values()})
            status = f"RECOGNIZED: {', '.join(names).upper()}"
        if sound is not None:
            sound.sync(result.actions)
        elapsed = wall_time - previous_time
        previous_time = wall_time
        fps = 0.9 * fps + 0.1 * (1.0 / elapsed if elapsed > 0 else 0)
        primates = sum(d[6] in PRIMATE_LABELS for d in result.detections)
        birds = sum(d[6] == "bird" for d in result.detections)
        people = sum(d[6] == "person" for d in result.detections)
        draw_hud(frame, [
            f"Model: {mode}",
            f"PAN {result.pan:+6.1f} deg   TILT {result.tilt:+6.1f} deg",
            f"Primates {primates}  Birds {birds}  People {people}",
            f"Sprays {result.sprays}   FPS {fps:4.1f}",
        ], status, color)

        cv2.imshow("SmartFazzaa - Live", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return
        if key == ord("m") and sound is not None:
            sound.set_muted(not sound.muted)
            print("الصوت مكتوم" if sound.muted else "الصوت يعمل (هادئ، للاختبار فقط)")
        if key == ord("s"):
            name = datetime.now().strftime("shot_%Y%m%d_%H%M%S_%f.png")
            try:
                saved = cv2.imwrite(name, frame)
            except cv2.error:
                saved = False
            print(f"حُفظت اللقطة: {name}" if saved else f"تعذر حفظ اللقطة: {name}")
        ok, frame = cap.read()

    if isinstance(source, int):
        raise SystemExit(f"انقطع بث الكاميرا {source}.")


def main():
    parser = argparse.ArgumentParser(description="SmartFazzaa live simulator")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=CAMERA_INDEX)
    inputs.add_argument("--video", type=Path, help="local video file")
    inputs.add_argument("--gui", action="store_true", help="open the SmartFazzaa desktop interface")
    parser.add_argument("--model", choices=("yoloe",), default="yoloe", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gui or len(sys.argv) == 1:
        # Reuse the already loaded engine when this file runs as a script.
        from smartfazzaa_ui import launch
        launch(sys.modules[__name__])
        return
    if args.video is not None and not args.video.is_file():
        parser.error("--video must point to an existing local file")
    source = args.camera if args.video is None else str(args.video)
    print("تحميل النماذج...")
    predict, mode = load_detector("yoloe")
    print(mode)

    cap = cv2.VideoCapture(source)
    sound = SoundPlayer()
    print("ملاحظة: الصوت للاختبار فقط وهو هادئ عمداً. اضغط M لكتمه.")
    try:
        run_video(cap, source, predict, mode, sound)
    finally:
        sound.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
