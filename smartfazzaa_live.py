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
CONF_GENERAL = 0.40              # أقل ثقة للإنسان والماشية
CONF_BIRD = 0.30                 # أقل ثقة للطيور (قرار 2026-12-15، يُقاس لاحقاً)

FOV_H, FOV_V = 60.0, 40.0        # زاوية رؤية الكاميرا التقريبية (درجات)
TURRET_SPEED = 0.40              # سرعة دوران الرشاش الافتراضي (0 بطيء .. 1 فوري)
LOCK_RADIUS = 30                 # نصف قطر منطقة الإقفال بالبكسل
LOCK_FRAMES = 8                  # إطارات متتالية داخل المنطقة قبل الرش
SPRAY_SECONDS = 1.2              # مدة الرشة الواحدة
COOLDOWN_SECONDS = 2.0            # انتظار بعد انتهاء أو إلغاء الرش
CONFIRM_FRAMES = 3                # نفس الهدف في ثلاثة إطارات متتالية
TARGET_MATCH_IOU = 0.25
DUPLICATE_IOU = 0.65
MAX_SPRAYERS = 4                  # simulated sprayers (one per baboon), all working as one group
SAME_ANIMAL_IOU = 0.55            # a new box overlapping a tracked box this much is the same animal

# فئات COCO في النموذج الأصلي
PERSON = 0
BIRD = 14
LIVESTOCK = {16: "dog", 17: "horse", 18: "sheep", 19: "cow"}
GENERAL_CLASSES = [PERSON, BIRD, *LIVESTOCK.keys()]
GENERAL_LABELS = ("person", "bird", *LIVESTOCK.values())
LIVESTOCK_LABELS = (*LIVESTOCK.values(), "camel", "donkey")
ROUND2_WEIGHTS = Path(__file__).resolve().parent / "training" / "overnight_round2" / "training" / "weights" / "best.pt"
STOCK_WEIGHTS = Path(__file__).resolve().parent / "training" / "overnight_20261216" / "assets" / "yolo26s.pt"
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
    "report": ("ALERT: BABOONS NOT LEAVING (test only)", RED),
    "returned": ("BABOONS RETURNED: ALL DETERRENTS", RED),
    "away": ("BABOONS DRIVEN AWAY (test only)", GREEN),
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
    "report": "ALERT: BABOONS NOT LEAVING (test only; may be sent to the authorities later)",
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


def general_threshold(label):
    """Birds use their own lower threshold; people and livestock keep CONF_GENERAL."""
    return CONF_BIRD if label == "bird" else CONF_GENERAL


def keep_general(detections):
    return [d for d in detections if d[6] in GENERAL_LABELS and d[4] >= general_threshold(d[6])]


def merge_with_round2(general, primates, trained_general):
    """Combine a general detector's boxes with Round 2: Round 2 supplies primates and any extra person
    not already boxed (IoU >= 0.50); a weak monkey box on a clearly stronger bird box is dropped."""
    people = [d for d in general if d[6] == "person"]
    extra_people = [d for d in trained_general if d[6] == "person"
                    and not any(box_iou(d[:4], other[:4]) >= 0.50 for other in people)]
    strong_birds = [d for d in general if d[6] == "bird" and d[4] >= 0.55]
    primates = [d for d in primates if d[4] > 0.40
                or not any(bird[4] - d[4] >= 0.15 and box_iou(d[:4], bird[:4]) >= 0.65
                           for bird in strong_birds)]
    return primates, general + extra_people


def load_detector(backend, yoloe_image_size=YOLOE_IMAGE_SIZE):
    if backend == "hybrid":
        predict_yoloe, _ = load_detector("yoloe", yoloe_image_size)
        predict_round2, _ = load_detector("round2")

        def predict(frame):
            _, general = predict_yoloe(frame)
            primates, trained_general = predict_round2(frame)
            return merge_with_round2(general, primates, trained_general)

        return predict, "YOLOE + Round 2"

    if backend == "stock_round2":
        # Owner request 2026-12-16: YOLO26s pretrained on COCO (not fine-tuned by us) supplies person, bird
        # and farm animals; YOLO Round 2 supplies primates. Same merge rule as the YOLOE hybrid.
        if not STOCK_WEIGHTS.is_file():
            raise FileNotFoundError(f"YOLO26s COCO weights are missing: {STOCK_WEIGHTS}")
        stock_model = YOLO(str(STOCK_WEIGHTS))
        predict_round2, _ = load_detector("round2")

        def predict(frame):
            detections = detect(stock_model, frame, min(CONF_GENERAL, CONF_BIRD), classes=GENERAL_CLASSES, imgsz=640)
            general = keep_general(detections)
            primates, trained_general = predict_round2(frame)
            return merge_with_round2(general, primates, trained_general)

        return predict, "YOLO26s (COCO) + Round 2"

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
            detections = detect(model, frame, min(CONF_BABOON, CONF_GENERAL, CONF_BIRD), imgsz=yoloe_image_size)
            primates = [d for d in detections if d[6] in PRIMATE_LABELS and d[4] >= CONF_BABOON]
            return primates, keep_general(detections)

        return predict, "YOLOE-26s (experimental)"

    if backend == "round2":
        if not ROUND2_WEIGHTS.is_file():
            raise FileNotFoundError(f"YOLO Round 2 weights are missing: {ROUND2_WEIGHTS}")
        model = YOLO(str(ROUND2_WEIGHTS))

        def predict(frame):
            detections = detect(model, frame, min(CONF_BABOON, CONF_GENERAL, CONF_BIRD), imgsz=640)
            primates = [d for d in detections if d[6] in PRIMATE_LABELS and d[4] >= CONF_BABOON]
            general = [d for d in detections if d[6] in ("person", "bird", *LIVESTOCK_LABELS)
                       and d[4] >= general_threshold(d[6])]
            return primates, general

        return predict, "YOLO Round 2"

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
        general = detect(general_model, frame, min(CONF_GENERAL, CONF_BIRD), GENERAL_CLASSES)
        return [d for d in primates if d[6] in PRIMATE_LABELS], keep_general(general)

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


class Turret:
    """One simulated sprayer: its own crosshair, target, confirmation, lock and spray timing."""

    def __init__(self, rest):
        self.aim = rest.copy()
        self.target = None
        self.confirm_count = 0
        self.lock_count = 0
        self.spray_until = 0.0
        self.next_spray = 0.0

    def cancel_spray(self, now):
        if now < self.spray_until:
            self.next_spray = now + COOLDOWN_SECONDS
        self.spray_until = 0.0
        self.lock_count = 0

    def release(self, now):
        self.cancel_spray(now)
        self.target = None
        self.confirm_count = 0

    @property
    def confirmed(self):
        return self.target is not None and self.confirm_count >= CONFIRM_FRAMES


class SprayerSimulation:
    """Baboons in view are one group: up to MAX_SPRAYERS turrets share one deterrence ladder."""

    def __init__(self, width, height, ladder=None):
        # ladder=None keeps the plain behaviour (water as soon as the target is locked).
        # The apps pass a DeterrenceLadder through new_simulation().
        self.ladder = ladder
        self.rest = np.array([width / 2, height / 2])
        self.turrets = [Turret(self.rest)]    # the first turret is always there (one baboon = a group of one)
        self.sprays = 0                       # every single spray; the ladder counts rounds instead

    # The first turret answers for the old single-target names (HUD, benchmark, older tests).
    target = property(lambda self: self.turrets[0].target)
    aim = property(lambda self: self.turrets[0].aim)
    confirm_count = property(lambda self: self.turrets[0].confirm_count)
    lock_count = property(lambda self: self.turrets[0].lock_count)
    next_spray = property(lambda self: self.turrets[0].next_spray)
    spray_until = property(lambda self: self.turrets[0].spray_until)

    def cancel_spray(self, now):
        for turret in self.turrets:
            turret.cancel_spray(now)

    @property
    def actions(self):
        return self.ladder.actions if self.ladder else ()

    @property
    def stage(self):
        return self.ladder.stage if self.ladder else None

    @property
    def notice(self):
        return self.ladder.notice if self.ladder else ""

    @property
    def fast(self):
        return bool(self.ladder and self.ladder.fast)

    def _free_turret(self, det):
        idle = [t for t in self.turrets if t.target is None]
        if idle:
            center = box_center(det)
            return min(idle, key=lambda t: float(np.linalg.norm(t.aim - center)))
        if len(self.turrets) < MAX_SPRAYERS:
            self.turrets.append(Turret(self.rest))
            return self.turrets[-1]
        return None

    def _assign(self, primates, now):
        """Each turret keeps the detection that overlaps its target most; new ones take free turrets."""
        active = [t for t in self.turrets if t.target is not None]
        pairs = sorted(
            ((box_iou(t.target, d), i, j) for i, t in enumerate(active) for j, d in enumerate(primates)
             if box_iou(t.target, d) >= TARGET_MATCH_IOU),
            reverse=True,
        )
        used_turrets, used_dets = set(), set()
        for _, i, j in pairs:
            if i in used_turrets or j in used_dets:
                continue
            used_turrets.add(i)
            used_dets.add(j)
            active[i].target = primates[j]
            active[i].confirm_count += 1
        for i, turret in enumerate(active):
            if i not in used_turrets:
                turret.release(now)
        taken = [primates[j] for j in used_dets]
        for j in sorted((j for j in range(len(primates)) if j not in used_dets), key=lambda j: -box_area(primates[j])):
            det = primates[j]
            if any(box_iou(det, other) >= SAME_ANIMAL_IOU for other in taken):
                continue            # a second box on the same animal
            turret = self._free_turret(det)
            if turret is None:
                break               # more baboons than sprayers: the extra ones only get sound and light
            turret.release(now)
            turret.target, turret.confirm_count = det, 1
            taken.append(det)

    def update(self, primates, blockers, now, birds=()):
        if blockers:
            for turret in self.turrets:
                turret.release(now)
        else:
            self._assign(primates, now)

        water_ok = True
        if self.ladder is not None:
            confirmed = not blockers and any(t.confirmed for t in self.turrets)
            self.ladder.update(now, confirmed, bool(birds), bool(blockers))
            water_ok = self.ladder.water_allowed

        for turret in self.turrets:
            if blockers:
                turret.aim += (box_center(max(blockers, key=box_area)) - turret.aim) * TURRET_SPEED
            elif not turret.confirmed:
                turret.aim += (self.rest - turret.aim) * 0.05
            else:
                center = box_center(turret.target)
                turret.aim += (center - turret.aim) * TURRET_SPEED
                if np.linalg.norm(center - turret.aim) >= LOCK_RADIUS:
                    turret.cancel_spray(now)
                elif now >= turret.next_spray and water_ok:
                    turret.lock_count += 1
                    if turret.lock_count >= LOCK_FRAMES:
                        if self.ladder is not None and not any(now < o.spray_until for o in self.turrets):
                            self.ladder.sprays += 1     # a new spray round of the group
                        turret.spray_until = now + SPRAY_SECONDS
                        turret.next_spray = turret.spray_until + COOLDOWN_SECONDS
                        self.sprays += 1
                        turret.lock_count = 0
        return any(now < t.spray_until for t in self.turrets)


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


def countdown_text(seconds):
    seconds = int(seconds + 0.999)
    return f"{seconds // 60}:{seconds % 60:02d}"


def draw_away_notice(img, seconds_left):
    """Top-center message after the group was driven away, with the return-window countdown."""
    width = img.shape[1]
    lines = ["BABOONS DRIVEN AWAY (test only; may be sent to the authorities later)",
             f"RETURN WINDOW {countdown_text(seconds_left)}  -  a return gets all deterrents at once"]
    for i, text in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x, y = max(6, (width - tw) // 2), 30 + i * 30
        cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + 8), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN if i == 0 else WHITE, 2)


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
    sprayers: int = 0        # baboons with a confirmed sprayer now (group size, at most MAX_SPRAYERS)
    notice: str = ""         # "driven_away" while the return window is open
    window_left: float = 0.0 # seconds left in the return window (countdown)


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
    livestock = [d for d in general if d[6] in LIVESTOCK_LABELS]
    # Owner decision 2026-12-16 (F6): a baboon in view keeps every deterrent even when a farm-animal
    # label appears next to it (or on it: a wrong label). Only a person still stops everything.
    blockers = people + ([] if primates else livestock)

    for group, color in ((primates, RED), (birds, YELLOW), (people, GREEN), (livestock, CYAN)):
        for det in group:
            draw_box(frame, det, color, det[6])

    detections = tuple(sorted(primates + birds + blockers, key=lambda item: item[4], reverse=True))
    if simulation is None:
        return FrameResult("photo", detections)

    spraying = simulation.update(primates, blockers, now, birds)
    turrets = simulation.turrets
    confirmed_turrets = [t for t in turrets if t.confirmed]
    primary = confirmed_turrets[0] if confirmed_turrets else turrets[0]
    confirmed = bool(confirmed_turrets)
    if people:
        status = "safety"            # the safety-stop wording is only for people
    elif livestock and not primates:
        status = "animal"            # farm animals alone: the name only, no deterrent
    elif spraying:
        status = "spray"
    elif confirmed and all(now < t.next_spray for t in confirmed_turrets):
        status = "cooldown"
    elif confirmed and simulation.stage in ("ultrasonic", "sound", "light", "report"):
        status = simulation.stage
    elif confirmed and simulation.fast:
        status = "returned"
    elif confirmed:
        status = "tracking"
    elif any(t.target is not None for t in turrets):
        status = "confirming"
    elif birds:
        status = "birds"
    elif simulation.notice:
        status = "away"
    else:
        status = "searching"

    height, width = frame.shape[:2]
    shown = [(i, t) for i, t in enumerate(turrets) if t.target is not None or i == 0]
    several = sum(t.target is not None for t in turrets) >= 2
    for i, turret in shown:
        is_spraying = now < turret.spray_until
        if turret.confirmed:
            cv2.line(frame, tuple(map(int, turret.aim)), tuple(map(int, box_center(turret.target))), ORANGE, 1)
        if is_spraying:
            nozzle_x = width * (i + 1) // (MAX_SPRAYERS + 1) if several else width // 2
            draw_spray(frame, (nozzle_x, height - 5), turret.aim, now)
        cross_color = RED if is_spraying else ORANGE if turret.confirmed else WHITE
        draw_crosshair(frame, turret.aim, cross_color, 3 if is_spraying else 2)
        if several:
            cv2.putText(frame, str(i + 1), (int(turret.aim[0]) + 30, int(turret.aim[1]) - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, cross_color, 2)
        if turret.lock_count > 0:
            fraction = turret.lock_count / LOCK_FRAMES
            x, y = int(turret.aim[0]) - 30, int(turret.aim[1]) + 48
            cv2.rectangle(frame, (x, y), (x + 60, y + 8), WHITE, 1)
            cv2.rectangle(frame, (x, y), (x + int(60 * fraction), y + 8), RED, -1)

    actions = tuple(simulation.actions) + (("water",) if spraying else ())
    draw_deterrents(frame, actions, now)
    window_left = simulation.ladder.window_left(now) if simulation.ladder else 0.0
    if simulation.notice:
        draw_away_notice(frame, window_left)

    aim = primary.aim
    pan = (aim[0] - width / 2) / width * FOV_H
    tilt = -(aim[1] - height / 2) / height * FOV_V
    return FrameResult(status, detections, spraying, simulation.sprays, pan, tilt, actions, len(confirmed_turrets),
                       simulation.notice, window_left)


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
            names = sorted({d[6] for d in result.detections if d[6] in LIVESTOCK_LABELS})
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
            f"Sprays {result.sprays}  Sprayers {result.sprayers}  FPS {fps:4.1f}",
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
