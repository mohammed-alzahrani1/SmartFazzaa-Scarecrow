"""Windows-first desktop interface for the existing SmartFazzaa engine."""

import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from smartfazzaa_cameras import camo_state, discover_cameras
from smartfazzaa_library import LibraryGallery, load_person_cutout
from smartfazzaa_scenarios import STAGES, STEP, ScenarioPlayer


ROOT = Path(__file__).resolve().parent
SETTINGS_FILE = ROOT / "ui_settings.json"   # local only (git-ignored): {"show_all_models": false, "detail_width": 300}
DETAIL_MIN, DETAIL_MAX_SHARE = 220, 0.60   # the scene-information panel: smallest width, largest share of the row
SCENE_TICK_MS = 66                         # demo scenes redraw about 15 times a second
SPEEDS = (1, 2, 4)
DETECTORS = {
    "yoloe": "YOLOE-26s",
    "world_pair": "YOLOv8s-Worldv2 + YOLOv8n",
    "round2": "YOLO Round 2",
    "hybrid": "YOLOE + Round 2",
    "stock_round2": "YOLO26s (COCO) + YOLO Round 2",
}
# Menu names per language: (Arabic, English). Only the new entry is translated; the others keep product names.
DETECTOR_LABELS = {
    "stock_round2": ("YOLO26s مدرَّب مسبقاً على COCO + YOLO Round 2",
                     "YOLO26s pretrained on COCO + YOLO Round 2"),
}
COPY = {
    "subtitle": ("مراقبة وكشف الأهداف", "Detection and tracking"),
    "language": ("English", "العربية"),
    "light": ("نهاري", "Light mode"), "dark": ("ليلي", "Dark mode"),
    "camera": ("كاميرا", "Camera"), "photos": ("صور", "Photos"), "video": ("فيديو", "Video"),
    "choose_photos": ("اختيار صور", "Choose photos"), "choose_video": ("اختيار فيديو", "Choose video"),
    "refresh": ("تحديث الكاميرات", "Refresh cameras"),
    "start": ("تشغيل المشهد", "Start scene"), "stop": ("إيقاف", "Stop"),
    "example": ("جرّب المقطع", "Play sample"),
    "previous": ("السابق", "Previous"), "next": ("التالي", "Next"),
    "details": ("معلومات المشهد", "Scene information"), "detections": ("الاكتشافات", "Detections"),
    "comparison": ("نتائج الاختبار", "Test results"),
    "comparison_title": ("اختبار YOLOE على جهازك", "YOLOE test on this PC"),
    "expected_hits": ("مشاهد صحيحة", "Expected class found"),
    "comparison_note": ("السرعة من اختبار كشف محلي. عدد المشاهد الصحيحة يخص صور الاختبار السابقة.",
                        "Speed covers offline detection. Expected-class counts are for the earlier test images."),
    "close": ("إغلاق", "Close"),
    "confidence": ("ثقة الكشف", "Confidence"), "rate": ("إطار/ث", "FPS"),
    "sprayer": ("الرش الافتراضي", "Simulated spray"), "on": ("يعمل", "On"), "off": ("متوقف", "Off"),
    "model": ("النموذج", "Model"),
    "model_missing": ("أوزان YOLOE-26s أو مشفّر MobileCLIP غير موجودة داخل weights.",
                      "YOLOE-26s or MobileCLIP weights are missing from weights/."),
    "pair_missing": ("تحتاج ملفات YOLOv8s-Worldv2 وYOLOv8n ومشفّر CLIP.",
                     "YOLOv8s-Worldv2, YOLOv8n or the CLIP encoder is missing."),
    "round2_missing": ("ملف أوزان YOLO Round 2 غير موجود.", "YOLO Round 2 weights are missing."),
    "hybrid_missing": ("تحتاج أوزان YOLOE وRound 2 ومشفّر MobileCLIP.",
                       "The hybrid needs YOLOE and Round 2 weights and the MobileCLIP encoder."),
    "stock_round2_missing": ("تحتاج أوزان YOLO26s المدرَّب مسبقاً على COCO وأوزان Round 2.",
                             "This option needs the YOLO26s COCO weights and the Round 2 weights."),
    "ready": ("جاهز للتشغيل", "Ready"), "loading": ("جاري تحميل النموذج…", "Loading model…"),
    "stopping": ("جاري الإيقاف…", "Stopping…"), "stopped": ("تم الإيقاف", "Stopped"),
    "finished": ("انتهى الفيديو", "Video ended"), "scanning": ("جاري البحث عن الكاميرات…", "Looking for cameras…"),
    "no_cameras": ("لم تُكتشف كاميرات فيديو", "No video cameras detected"),
    "scan_failed": ("تعذّر جلب الكاميرات. جرّب التحديث.", "Could not list cameras. Try refreshing."),
    "camera_gone": ("الكاميرا غير موجودة الآن. حدّث القائمة.", "This camera is no longer available. Refresh the list."),
    "camera_failed": ("تعذّر قراءة الكاميرا. تأكد من اتصالها وإغلاق أي برنامج يستخدمها.",
                      "Could not read the camera. Check the connection and close any app using it."),
    "video_failed": ("تعذّر قراءة الفيديو. اختر ملف فيديو قابل للتشغيل.",
                     "Could not read the video. Choose a playable video file."),
    "photo_failed": ("تعذّر قراءة الصورة. جرّب ملف صورة آخر.", "Could not read the image. Try a different file."),
    "process_failed": ("تعذّرت المعالجة. التفاصيل أدناه.", "Processing failed. See the details below."),
    "camo_detected": ("Camo موجود ضمن مصادر الفيديو", "Camo is listed as a video source"),
    "camo_installed": ("Camo Studio موجود. شغّله ووصّل الجوال ثم حدّث القائمة.",
                       "Camo Studio is installed. Open it, connect the phone, then refresh."),
    "camo_driver": ("مكونات Camo موجودة. افتح Camo Studio ثم حدّث المصادر.",
                    "Camo components found. Open Camo Studio, then refresh the sources."),
    "camo_not_found": ("لم يُكتشف Camo Studio", "Camo Studio was not detected"),
    "source_hint": ("اختر مصدرًا ثم اضغط تشغيل المشهد", "Choose a source, then start the scene"),
    "searching": ("يبحث عن هدف", "Searching"), "lost": ("اختفى الهدف · الرش متوقف", "Target lost · spray off"),
    "confirming": ("جاري تأكيد الهدف", "Confirming target"), "tracking": ("يتتبّع البابون", "Tracking baboon"),
    "spray": ("رش افتراضي", "Simulated spray"), "cooldown": ("انتظار بين الرشات", "Cooldown"),
    "safety": ("إيقاف وقائي · إنسان", "Safety stop · person"),
    "animal": ("تم التعرف على", "Recognized"),
    "birds": ("تم التعرف على: طير", "Recognized: Bird"), "photo": ("تم تحليل الصورة", "Image analyzed"),
    "ultrasonic": ("موجات فوق صوتية · محاكاة", "Ultrasonic waves · simulated"),
    "sound": ("صوت تخويف · تجريبي هادئ", "Scare sound · quiet test"),
    "light": ("ضوء مزعج · محاكاة", "Annoying light · simulated"),
    "report": ("إنذار: القرود لا تغادر · للتجربة فقط", "Alert: baboons not leaving · test only"),
    "returned": ("القرود عادت · كل وسائل الردع معاً", "Baboons returned · all deterrents at once"),
    "away": ("أُبعدت القرود · للتجربة فقط", "Baboons driven away · test only"),
    "return_window": ("نافذة العودة", "Return window"), "sprayers": ("عدد الرشاشات", "Sprayers"),
    "act_ultrasonic": ("موجات", "Ultrasonic"), "act_sound": ("صوت", "Sound"), "act_light": ("ضوء", "Light"),
    "act_water": ("ماء", "Water"), "act_report": ("بلاغ", "Report"),
    "deterrence": ("الردع الحالي (محاكاة عدا الصوت)", "Active deterrence (simulated except sound)"),
    "none": ("لا يوجد", "None"),
    "mute": ("كتم الصوت", "Mute sound"), "unmute": ("تشغيل الصوت", "Unmute sound"),
    "sound_note": ("ملاحظة: الصوت للاختبار فقط، وهو هادئ عمداً، ومعه زر كتم.",
                   "Note: the sound is for testing only and deliberately quiet. A mute button is provided."),
    "person": ("إنسان", "Person"), "bird": ("طير", "Bird"), "dog": ("كلب", "Dog"),
    "horse": ("حصان", "Horse"), "sheep": ("غنم", "Sheep"), "cow": ("بقرة", "Cow"),
    "camel": ("جمل", "Camel"), "donkey": ("حمار", "Donkey"),
    "baboon": ("بابون", "Baboon"), "monkey": ("قرد", "Monkey"),
    "no_detections": ("ما ظهر أي كشف", "No detections"),
    # Demo library and demo scenes (2026-12-16)
    "other": ("أخرى…", "Other…"),
    "back_library": ("رجوع للمكتبة", "Back to library"),
    "photo_library": ("مكتبة الصور", "Photo library"), "video_library": ("مكتبة الفيديو", "Video library"),
    "library_note": ("أمثلة مختارة لتوضيح فكرة البرنامج. اختر مثالاً، أو «أخرى…» لملف من جهازك، "
                     "أو جرّب واقعياً بالكاميرا.",
                     "Selected examples that show how the program works. Pick one, use “Other…” for a file "
                     "of your own, or try it live with the camera."),
    "try_camera": ("جرّب بالكاميرا", "Try with the camera"),
    "scene_paused": ("المشهد متوقف مؤقتاً", "Scene paused"),
    "paused_overlay": ("متوقف مؤقتاً · اضغط «تشغيل المشهد» للمتابعة", "Paused · press “Start scene” to continue"),
    "skip_person_sim": ("أخفِ الشخص أولاً عشان تجرّب مراحل الردع: وجود إنسان يوقف كل الردع.",
                        "Remove the person first to try the deterrence stages: a person stops every deterrent."),
    "skip_person_real": ("في الصورة إنسان، فالإيقاف الأمني يمنع كل الردع، والتخطي غير متاح.",
                         "There is a person in the photo: the safety stop blocks every deterrent, so skipping is off."),
    "skip_no_primate": ("ما في الصورة قرد، فما فيه مراحل ردع للتخطي.",
                        "No monkey in the photo, so there are no deterrence stages to skip to."),
    "skip_failed": ("ما وصل المشهد لهذه المرحلة بسبب ما في الصورة (مثلاً حيوان مزرعة يوقف الردع).",
                    "The scene could not reach this stage because of what is in the photo "
                    "(for example a farm animal that stops the deterrents)."),
    "library_empty": ("المكتبة فاضية حالياً. استخدم «أخرى».", "The library is empty. Use “Other”."),
    "credits": ("المصادر والتراخيص", "Sources and licenses"),
    "supported": ("الحيوانات المدعومة", "Supported animals"),
    "supported_list": ("قرود · طيور · كلاب · خيول · غنم · أبقار\nوالإنسان: إيقاف أمني فوري",
                       "Monkeys · Birds · Dogs · Horses · Sheep · Cows\nPeople: instant safety stop"),
    "skip_to": ("تخطَّ إلى:", "Skip to:"),
    "stage_ultrasonic": ("١ موجات", "1 Ultrasonic"), "stage_sound": ("٢ صوت", "2 Sound"),
    "stage_light": ("٣ ضوء", "3 Light"), "stage_water": ("٤ ماء", "4 Water"),
    "stage_report": ("٥ بلاغ", "5 Report"), "stage_away": ("غادرت", "Left"),
    "stage_returned": ("عادت", "Returned"),
    "person_on": ("ظهور شخص (محاكاة)", "Person appears (simulated)"),
    "person_off": ("إخفاء الشخص", "Remove person"),
    "restart": ("من البداية", "Restart"), "speed": ("السرعة", "Speed"),
    "analyzing": ("جاري تحليل الصورة…", "Analyzing the photo…"),
    "scene_demo": ("مشهد توضيحي: الكشف حقيقي من النموذج، والزمن والردع محاكاة.",
                   "Demo scene: the detection is the model's real output; time and deterrence are simulated."),
    "explain_confirming": ("شاف البرنامج قرداً: يتأكد منه في 3 إطارات متتالية قبل أي ردع.",
                           "A monkey is seen: it must be confirmed in 3 frames in a row before any deterrent."),
    "explain_ultrasonic": ("المرحلة 1: القرد باقٍ، فتشتغل الموجات فوق الصوتية (محاكاة) 3 ثوانٍ.",
                           "Stage 1: the monkey stays, so ultrasonic waves start (simulated) for 3 seconds."),
    "explain_sound": ("المرحلة 2: ما زال باقياً، فيُضاف صوت التخويف (صوت تجريبي هادئ) 3 ثوانٍ.",
                      "Stage 2: still there, so the scare sound is added (quiet test sound) for 3 seconds."),
    "explain_light": ("المرحلة 3: ما زال باقياً، فيُضاف الضوء المزعج (وميض محاكى) 3 ثوانٍ.",
                      "Stage 3: still there, so the annoying light is added (simulated flashing) for 3 seconds."),
    "explain_water": ("المرحلة 4: بعد 9 ثوانٍ من البقاء يقفل الرشاش على القرد ويرش ماءً (محاكاة): "
                      "رشة 1.2 ثانية ثم انتظار ثانيتين.",
                      "Stage 4: after 9 seconds the sprayer locks on the monkey and sprays water (simulated): "
                      "1.2 s spray, then a 2 s pause."),
    "explain_report": ("المرحلة 5: بعد 5 جولات رش والقرود باقية يظهر بلاغ (للعرض فقط، لا يُرسل لأحد).",
                       "Stage 5: after 5 spray rounds with the monkeys still there, an alert appears "
                       "(display only, sent to nobody)."),
    "explain_away": ("القرود غادرت: تظهر رسالة الإبعاد، وتبدأ نافذة عودة 120 ثانية (قيمة تجريبية، والفعلي 600).",
                     "The monkeys left: a driven-away message and a 120 s return window start "
                     "(test value; real use 600)."),
    "explain_returned": ("القرود رجعت داخل نافذة العودة: كل وسائل الردع معاً بدون تدرّج، والبلاغ بعد جولتين.",
                         "The monkeys came back inside the window: every deterrent at once, no ladder; "
                         "the alert comes after 2 rounds."),
    "explain_person": ("ظهر إنسان: إيقاف أمني فوري لكل الردع والرش.",
                       "A person appeared: an instant safety stop for every deterrent and the spray."),
    "explain_birds": ("طيور فقط: صوت + ضوء، بدون ماء.", "Birds only: sound + light, no water."),
    "explain_animal": ("حيوان مزرعة (كلب، حصان، غنم، بقرة): يُعرض اسمه فقط بدون أي ردع.",
                       "A farm animal (dog, horse, sheep, cow): only its name is shown, no deterrent."),
    "explain_searching": ("ما فيه هدف في الصورة، فلا ردع.", "No target in the photo, so no deterrent."),
    "report_text": ("نص البلاغ التجريبي، لا يُرسل لأحد:\nتنبيه من الفزّاعة الذكية: مجموعة قرود عددها {n} ما زالت في "
                    "المزرعة بعد {r} جولات رش وكل وسائل الردع، يُرجى التدخل",
                    "Alert text (test only, sent to nobody):\nSmartFazzaa alert: a group of {n} monkey(s) is still on "
                    "the farm after {r} spray rounds and every deterrent. Please intervene."),
}
PALETTES = {
    "light": dict(bg="#f3f6f2", panel="#ffffff", ink="#193026", muted="#50665a", edge="#d5e1d7",
                  header="#173e32", header_ink="#f6fff8", accent="#216548", accent_ink="#ffffff",
                  chip="#e0f1e6", stage="#152820", warn="#9b3c26", warn_bg="#faeae1", select="#e9f3ec"),
    "dark": dict(bg="#141d18", panel="#1f2c24", ink="#eff8f0", muted="#b0c5b6", edge="#3e5145",
                 header="#142c22", header_ink="#eefdf3", accent="#abebc2", accent_ink="#122e22",
                 chip="#2a4838", stage="#0c1711", warn="#ffc1a5", warn_bg="#4a3027", select="#30483a"),
}


@dataclass(frozen=True)
class RenderedFrame:
    image: np.ndarray
    result: object
    mode: str
    fps: float | None
    status: str


class SourceError(Exception):
    pass


def read_photo(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def analyze_scene(engine, path, detector, cache, notice):
    """Run the real detector once on a photo for a demo scene: (prepared frame, content region, detections)."""
    try:
        frame = read_photo(path)
    except (OSError, cv2.error) as exc:
        raise SourceError("photo_failed") from exc
    if frame is None:
        raise SourceError("photo_failed")
    if detector not in cache:
        notice("loading")
        cache[detector] = engine.load_detector(detector)
    predict, _ = cache[detector]
    prepared, region = engine.fit_still_image(frame)
    return prepared, region, predict(prepared.copy())


def load_settings():
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    try:
        SETTINGS_FILE.write_text(json.dumps(settings, indent=1), encoding="utf8")
    except OSError:
        pass


def open_camera(camera):
    # Reconnecting a camera can reorder indices. Re-resolve the selected device first.
    current = next((item for item in discover_cameras() if item.identity == camera.identity), None)
    if current is None:
        raise SourceError("camera_gone")
    if current.api == "msmf":
        return cv2.VideoCapture(current.index, cv2.CAP_MSMF)
    return cv2.VideoCapture(current.identity, cv2.CAP_V4L2)


def run_source(engine, kind, source, detector, cache, stop, publish, notice, sound=None):
    """Decode/infer on a worker. The Tk thread owns every screen update.

    `sound` is an optional SoundPlayer (the quiet test sound), driven from the worker.
    """
    capture = None
    try:
        if kind == "photos":
            try:
                frame = read_photo(source)
            except (OSError, cv2.error) as exc:
                raise SourceError("photo_failed") from exc
            if frame is None:
                raise SourceError("photo_failed")
        else:
            capture = open_camera(source) if kind == "camera" else cv2.VideoCapture(str(source))
            if not capture.isOpened():
                raise SourceError("camera_failed" if kind == "camera" else "video_failed")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise SourceError("camera_failed" if kind == "camera" else "video_failed")

        if detector not in cache:
            notice("loading")
            cache[detector] = engine.load_detector(detector)
        predict, _ = cache[detector]
        if stop.is_set():
            return "stopped"

        if kind == "photos":
            prepared, content = engine.fit_still_image(frame)
            result = engine.analyze_frame(prepared, predict)
            publish(RenderedFrame(prepared[content], result, detector, None, result.status))
            return None

        source_fps = capture.get(cv2.CAP_PROP_FPS) if kind == "video" else 0.0
        interval = 1 / source_fps if math.isfinite(source_fps) and 0 < source_fps <= 240 else 0.0
        simulation, dimensions = None, None
        tracked = False
        previous, fps = None, 0.0
        for frame_index in itertools.count():
            if stop.is_set():
                return "stopped"
            frame_started = monotonic()
            if frame.shape[:2] != dimensions:
                dimensions = frame.shape[:2]
                simulation = engine.new_simulation(dimensions[1], dimensions[0])
                tracked = False
            source_time = frame_index * interval if interval else frame_started
            result = engine.analyze_frame(frame, predict, simulation, source_time)
            if sound is not None:
                sound.sync(result.actions)
            processed = monotonic()
            if previous is not None:
                speed = 1 / max(0.001, processed - previous)
                fps = 0.86 * fps + 0.14 * speed if fps else speed
            previous = processed
            if result.status in {"tracking", "spray", "cooldown", "ultrasonic", "sound", "light", "report", "returned"}:
                tracked = True
            status = "lost" if tracked and result.status == "searching" else result.status
            publish(RenderedFrame(frame, result, detector, fps or None, status))

            if stop.wait(max(0.0, interval - (monotonic() - frame_started))):
                return "stopped"
            ok, frame = capture.read()
            if not ok or frame is None:
                if kind == "camera":
                    raise SourceError("camera_failed")
                return "finished"
    finally:
        if sound is not None:
            sound.stop()
        if capture is not None:
            capture.release()


class SmartFazzaaWindow:
    def __init__(self, root, engine):
        self.root, self.engine = root, engine
        self.language, self.theme, self.kind = "ar", "light", "camera"
        self.cameras, self.photo_paths, self.video_path = [], [], None
        self.photo_index = 0
        self.scanning, self.busy = False, False
        self.camera_message = "scanning"
        self.camo_message = None
        self.notice, self.error = "ready", ""
        self.result, self._tk_image = None, None
        self.stop_event = Event()
        self.sound = engine.SoundPlayer()      # quiet test sound; the Mute button silences it
        self.events, self.frames = Queue(), Queue(maxsize=1)
        self.cache = {}
        self.detector = "yoloe"
        self.detector_assets = {
            "yoloe": (engine.YOLOE_WEIGHTS, engine.YOLOE_WEIGHTS.with_name("mobileclip2_b.ts")),
            "world_pair": (engine.WORLD_WEIGHTS, engine.COCO_WEIGHTS, engine.WORLD_ENCODER),
            "round2": (engine.ROUND2_WEIGHTS,),
            "hybrid": (engine.YOLOE_WEIGHTS, engine.YOLOE_WEIGHTS.with_name("mobileclip2_b.ts"),
                       engine.ROUND2_WEIGHTS),
            "stock_round2": (engine.STOCK_WEIGHTS, engine.ROUND2_WEIGHTS),
        }
        # Owner decision 2026-12-16: the default is YOLO26s pretrained on COCO + YOLO Round 2.
        # If its local weights are missing (they live in the untracked training/ folder), fall back to YOLOE-26s.
        if self.detector_available_for("stock_round2"):
            self.detector = "stock_round2"
        if not self.detector_available():
            self.notice = "model_missing"
        # Owner request 2026-12-16: only the default model is listed; the others are hidden, not removed.
        # Set "show_all_models": true in ui_settings.json to list them again.
        self.settings = load_settings()
        self.detail_width = int(self.settings.get("detail_width", 270))
        self.visible_detectors = tuple(DETECTORS) if self.settings.get("show_all_models") else (self.detector,)
        self.view = "stage"                 # "stage" (picture + information) or "gallery" (demo library)
        self.galleries = {}
        self.library_item = None
        self.scene, self.scene_region, self.scene_paused = None, None, False
        self.scene_speed, self.scene_carry, self.scene_clock = 1, 0.0, monotonic()
        self._pane_order = None
        self.theme_widgets = []
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        root.title("SmartFazzaa")
        root.geometry("1050x790")
        root.minsize(760, 545)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.stop())
        self.build()
        self.apply_theme()
        self.update_text()
        self.refresh_cameras()
        self.root.after(25, self.poll)
        self.root.after(SCENE_TICK_MS, self.scene_tick)

    def t(self, key):
        values = COPY.get(key)
        return values[int(self.language == "en")] if values else str(key)

    def paint(self, widget, background, foreground=None):
        self.theme_widgets.append((widget, background, foreground))
        return widget

    def panel(self, parent, surface="bg", **options):
        return self.paint(tk.Frame(parent, **options), surface)

    def label(self, parent, surface="panel", tone="ink", size=11, bold=False, **options):
        font = ("Segoe UI", size, "bold" if bold else "normal")
        return self.paint(tk.Label(parent, font=font, **options), surface, tone)

    def button(self, parent, handler, style="SF.TButton"):
        return ttk.Button(parent, command=handler, style=style, takefocus=True)

    def build(self):
        self.top = self.panel(self.root, "header", padx=20, pady=12)
        self.top.pack(fill="x")
        self.brand = self.label(self.top, "header", "header_ink", 20, True, text="SmartFazzaa")
        self.subtitle = self.label(self.top, "header", "header_ink", 10)
        self.language_button = self.button(self.top, self.toggle_language)
        self.theme_button = self.button(self.top, self.toggle_theme)

        self.body = self.panel(self.root, padx=16, pady=12)
        self.body.pack(fill="both", expand=True)
        self.toolbar = self.panel(self.body)
        self.toolbar.pack(fill="x", pady=(0, 10))
        self.tabs = {kind: self.button(self.toolbar, lambda item=kind: self.select_source(item))
                     for kind in ("camera", "photos", "video")}
        self.source_bar = self.panel(self.body)
        self.source_bar.pack(fill="x", pady=(0, 4))
        self.camera_picker = ttk.Combobox(self.source_bar, state="disabled", width=24,
                                          style="SF.TCombobox", exportselection=False)
        self.refresh_button = self.button(self.source_bar, self.refresh_cameras)
        self.back_button = self.button(self.source_bar, self.back_to_library)
        self.file_button = self.button(self.source_bar, self.choose_files)
        self.file_label = self.label(self.source_bar, "bg", "muted", 10, width=30)
        self.start_button = self.button(self.source_bar, self.start_or_stop, "Primary.TButton")
        self.camo_hint = self.label(self.body, "bg", "muted", 10)
        self.camo_hint.pack(fill="x", pady=(0, 8))

        self.content = self.panel(self.body)
        self.content.pack(fill="both", expand=True)
        # The picture and the scene-information panel share a row split by a draggable divider (sash).
        self.paned = tk.PanedWindow(self.content, orient="horizontal", sashwidth=10, bd=0,
                                    sashrelief="flat", opaqueresize=True, sashcursor="sb_h_double_arrow")
        self.paned.pack(fill="both", expand=True)
        self.paned.bind("<ButtonRelease-1>", self.remember_detail_width)
        self.canvas = tk.Canvas(self.paned, highlightthickness=0, width=540, height=340)
        self.canvas.bind("<Configure>", self.redraw)
        self.detail = self.panel(self.paned, "panel", padx=14, pady=12, highlightthickness=1)
        self.detail.bind("<Configure>", self.wrap_detail)
        self.heading = self.label(self.detail, size=13, bold=True)
        self.heading.pack(fill="x")
        self.supported_label = self.label(self.detail, "chip", "ink", 9, padx=8, pady=5, wraplength=227)
        self.supported_label.pack(fill="x", pady=(6, 0))
        self.state_label = self.label(self.detail, size=11, bold=True, pady=7, wraplength=227)
        self.state_label.pack(fill="x", pady=(8, 8))
        self.model_label = self.label(self.detail, tone="muted", size=9)
        self.model_label.pack(fill="x")
        self.model_picker = ttk.Combobox(self.detail, state="readonly", values=self.detector_names(),
                                          width=28, style="SF.TCombobox", exportselection=False)
        self.model_picker.current(self.visible_detectors.index(self.detector))
        self.model_picker.pack(fill="x", pady=(2, 8))
        self.model_picker.bind("<<ComboboxSelected>>", self.select_detector)
        self.rate_label = self.label(self.detail, tone="muted", size=10)
        self.rate_label.pack(fill="x")
        self.spray_label = self.label(self.detail, tone="muted", size=10)
        self.spray_label.pack(fill="x", pady=(0, 2))
        self.actions_label = self.label(self.detail, tone="muted", size=10, wraplength=227)
        self.actions_label.pack(fill="x", pady=(0, 8))
        table_bar = self.panel(self.detail, "panel")
        table_bar.pack(fill="x")
        self.table_heading = self.label(table_bar, size=11, bold=True)
        self.confidence_heading = self.label(table_bar, tone="muted", size=9)
        self.rows = []
        for _ in range(5):
            row = self.panel(self.detail, "panel")
            row.pack(fill="x", pady=1)
            self.rows.append((self.label(row, size=10), self.label(row, size=10, tone="muted")))
        self.mute_button = self.button(self.detail, self.toggle_mute)
        self.mute_button.pack(fill="x", pady=(8, 0))
        self.sound_note = self.label(self.detail, tone="muted", size=9, wraplength=227)
        self.sound_note.pack(fill="x", pady=(2, 0))
        self.comparison_button = self.button(self.detail, self.show_comparison)
        self.comparison_button.pack(fill="x", pady=(8, 0))

        # Demo-scene controls (photos only): skip buttons, simulated person, restart, speed, explanation.
        self.scene_bar = self.panel(self.body, "panel", padx=10, pady=8, highlightthickness=1)
        self.scene_row = self.panel(self.scene_bar, "panel")
        self.scene_row.pack(fill="x")
        self.skip_label = self.label(self.scene_row, size=10, bold=True)
        # Parent is the bar itself so a button can be packed into either row (pack -in needs a common parent).
        self.stage_buttons = {stage: self.button(self.scene_bar, lambda s=stage: self.skip_scene(s))
                              for stage in STAGES}
        self.scene_row2 = self.panel(self.scene_bar, "panel")
        self.scene_row2.pack(fill="x", pady=(6, 0))
        self.person_button = self.button(self.scene_row2, self.toggle_person)
        self.restart_button = self.button(self.scene_row2, self.restart_scene)
        self.speed_button = self.button(self.scene_row2, self.cycle_speed)
        self.explain_label = self.label(self.scene_bar, size=10, wraplength=900)
        self.explain_label.pack(fill="x", pady=(6, 0))
        self.report_label = self.label(self.scene_bar, "warn_bg", "warn", 10, True, wraplength=900, padx=8, pady=6)
        self.demo_label = self.label(self.scene_bar, tone="muted", size=8)
        self.demo_label.pack(fill="x", pady=(4, 0))
        self.scene_bar.bind("<Configure>", lambda e: [label.configure(wraplength=max(200, e.width - 40))
                                                      for label in (self.explain_label, self.report_label)])
        self.return_to_gallery = False
        self.skip_message = ""

        self.footer = self.panel(self.body)
        # Footer and scene bar are packed at the bottom before the content, so they never get pushed off-screen.
        self.footer.pack(fill="x", side="bottom", pady=(8, 0), before=self.content)
        self.message = self.label(self.footer, "bg", "muted", 10, wraplength=480)
        self.previous_button = self.button(self.footer, lambda: self.move_photo(-1))
        self.next_button = self.button(self.footer, lambda: self.move_photo(1))
        self.count_label = self.label(self.footer, "bg", "muted", 10)

    def apply_theme(self):
        self.colors = PALETTES[self.theme]
        p = self.colors
        self.root.configure(bg=p["bg"])
        self.root.option_add("*TCombobox*Listbox.background", p["panel"])
        self.root.option_add("*TCombobox*Listbox.foreground", p["ink"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", p["select"])
        for widget, bg, fg in self.theme_widgets:
            widget.configure(bg=p[bg], **({"fg": p[fg]} if fg else {}))
        self.detail.configure(highlightbackground=p["edge"])
        self.scene_bar.configure(highlightbackground=p["edge"])
        self.paned.configure(bg=p["bg"])
        self.canvas.configure(bg=p["stage"])
        for gallery in self.galleries.values():
            for entry in gallery.cards:
                entry["card"].configure(highlightbackground=p["edge"])
        for style, bg, fg in (
            ("SF.TButton", "panel", "ink"), ("Selected.TButton", "select", "ink"),
            ("Primary.TButton", "accent", "accent_ink"),
        ):
            self.style.configure(style, font=("Segoe UI", 10), padding=(10, 6), borderwidth=1,
                                 background=p[bg], foreground=p[fg], bordercolor=p["edge"], focuscolor=p["accent"])
            self.style.map(style, foreground=[("disabled", p["muted"])],
                           background=[("active", p["select"]), ("disabled", p["bg"])],
                           bordercolor=[("focus", p["accent"])])
            if style == "Primary.TButton":
                self.style.map(style, foreground=[("active", p["accent_ink"]), ("disabled", p["muted"])],
                               background=[("active", p["accent"]), ("disabled", p["bg"])])
        self.style.configure("SF.TCombobox", padding=5, selectbackground=p["panel"], selectforeground=p["ink"],
                             fieldbackground=p["panel"], background=p["panel"], foreground=p["ink"],
                             bordercolor=p["edge"], arrowcolor=p["ink"], font=("Segoe UI", 10))
        self.style.map("SF.TCombobox", fieldbackground=[("readonly", p["panel"]), ("disabled", p["bg"])],
                       selectbackground=[("readonly", p["panel"])], foreground=[("disabled", p["muted"])])
        self.style.configure("SF.Treeview", background=p["panel"], foreground=p["ink"],
                             fieldbackground=p["panel"], rowheight=28, borderwidth=0)
        self.style.configure("SF.Treeview.Heading", background=p["chip"], foreground=p["ink"])
        self.update_result()
        self.redraw()

    def detector_names(self):
        index = int(self.language == "en")
        return tuple(DETECTOR_LABELS[key][index] if key in DETECTOR_LABELS else DETECTORS[key]
                     for key in self.visible_detectors)

    def toggle_language(self):
        self.language = "en" if self.language == "ar" else "ar"
        self.update_text()

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self.apply_theme()
        self.update_text()

    def show_comparison(self):
        p = self.colors
        rtl = self.language == "ar"
        dialog = tk.Toplevel(self.root)
        dialog.title(self.t("comparison_title"))
        dialog.transient(self.root)
        dialog.resizable(False, False)
        dialog.configure(background=p["panel"], padx=16, pady=12)
        cols = ("model", "rate", "expected_hits")
        table = ttk.Treeview(dialog, columns=cols, displaycolumns=cols[::-1] if rtl else cols,
                             show="headings", style="SF.Treeview", height=1, selectmode="none")
        for key, width in zip(cols, (160, 78, 142)):
            table.heading(key, text=self.t(key), anchor="e" if rtl and key == "model" else "center")
            table.column(key, width=width, anchor="e" if rtl and key == "model" else "center", stretch=False)
        table.insert("", "end", values=("YOLOE-26s", "33.70", "8 / 9"))
        table.pack(fill="x")
        tk.Label(dialog, text=self.t("comparison_note"), bg=p["panel"], fg=p["muted"],
                 font=("Segoe UI", 10), wraplength=360, justify="right" if rtl else "left").pack(pady=8)
        close = self.button(dialog, dialog.destroy)
        close.configure(text=self.t("close"))
        close.pack(anchor="e" if rtl else "w")
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.wait_visibility()
        dialog.grab_set()
        close.focus_set()

    def update_text(self):
        natural = "right" if self.language == "ar" else "left"
        opposite = "left" if natural == "right" else "right"
        anchor = "e" if natural == "right" else "w"
        for widget in (self.brand, self.subtitle, self.language_button, self.theme_button):
            widget.pack_forget()
        self.subtitle.configure(text=self.t("subtitle"))
        self.brand.pack(side=natural)
        self.subtitle.pack(side=natural, padx=12)
        self.language_button.configure(text=self.t("language"))
        selected = self.model_picker.current()
        self.model_picker.configure(values=self.detector_names())
        if selected >= 0:
            self.model_picker.current(selected)
        self.theme_button.configure(text=self.t("dark" if self.theme == "light" else "light"))
        self.language_button.pack(side=opposite)
        self.theme_button.pack(side=opposite, padx=6)
        for kind, tab in self.tabs.items():
            tab.pack_forget()
            tab.configure(text=self.t(kind), style="Selected.TButton" if kind == self.kind else "SF.TButton")
            tab.pack(side=natural, padx=3)
        for widget in (self.camera_picker, self.refresh_button, self.back_button, self.file_button,
                       self.file_label, self.start_button):
            widget.pack_forget()
        if self.kind == "camera":
            self.camera_picker.pack(side=natural, padx=3)
            self.refresh_button.configure(text=self.t("refresh"))
            self.refresh_button.pack(side=natural, padx=3)
        elif self.view == "stage":
            self.back_button.configure(text=self.t("back_library"))
            self.back_button.pack(side=natural, padx=3)
            self.file_button.configure(text=self.t("other"))
            self.file_button.pack(side=natural, padx=3)
            self.file_label.pack(side=natural, padx=6)
        playing = self.busy or (self.scene is not None and not self.scene_paused)
        self.start_button.configure(text=self.t("stop" if playing else "start"))
        if self.view == "stage":
            self.start_button.pack(side=opposite)
        self.camo_hint.configure(text=(self.t(self.camo_message) if self.kind == "camera" and self.camo_message else ""),
                                 anchor=anchor)
        self.show_view()
        self.layout_panes()
        for key, label in (("details", self.heading), ("model", self.model_label), ("detections", self.table_heading)):
            label.configure(text=self.t(key), anchor=anchor)
        self.supported_label.configure(text=f'{self.t("supported")}: {self.t("supported_list")}',
                                       anchor=anchor, justify=natural)
        self.comparison_button.configure(text=self.t("comparison"))
        self.mute_button.configure(text=self.t("unmute" if self.sound.muted else "mute"))
        self.sound_note.configure(text=self.t("sound_note"), anchor=anchor, justify=natural)
        self.confidence_heading.configure(text=self.t("confidence"))
        for name, value in [(self.table_heading, self.confidence_heading), *self.rows]:
            name.pack_forget()
            value.pack_forget()
            name.pack(side=natural)
            value.pack(side=opposite)
        for label in (self.state_label, self.rate_label, self.spray_label, self.actions_label):
            label.configure(anchor=anchor, justify=natural)
        for widget in (self.previous_button, self.next_button, self.count_label, self.message):
            widget.pack_forget()
        self.message.pack(side=natural, fill="x", expand=True)
        self.message.configure(anchor=anchor, justify=natural)
        if self.kind == "photos" and len(self.photo_paths) > 1:
            self.next_button.configure(text=self.t("next"))
            self.previous_button.configure(text=self.t("previous"))
            self.next_button.pack(side=opposite, padx=3)
            self.count_label.pack(side=opposite, padx=5)
            self.previous_button.pack(side=opposite, padx=3)
        self.update_scene_bar()
        self.update_controls()
        self.update_result()
        self.redraw()

    # ------------------------------------------------------------------ layout: views and panes
    def gallery(self, kind):
        key = "photo" if kind == "photos" else "video"
        if key not in self.galleries:
            self.galleries[key] = LibraryGallery(self, self.content, key, self.pick_library_item, self.choose_files,
                                                 lambda: self.select_source("camera"))
            self.apply_theme()
        return self.galleries[key]

    def show_view(self):
        """Photos and videos open on their library; a picked item (or the camera) shows the stage."""
        current = self.gallery(self.kind) if self.kind != "camera" and self.view == "gallery" else None
        for gallery in self.galleries.values():
            if gallery is not current:
                gallery.stop_hover()          # no preview timer keeps running behind the stage (Codex C6)
                gallery.frame.pack_forget()
        if current is not None:
            self.paned.pack_forget()
            if not current.frame.winfo_ismapped():
                current.frame.pack(fill="both", expand=True)
            current.update_text()
        elif not self.paned.winfo_ismapped():
            self.paned.pack(fill="both", expand=True)

    def layout_panes(self):
        order = (self.detail, self.canvas) if self.language == "ar" else (self.canvas, self.detail)
        if order == self._pane_order:
            return
        for pane in self.paned.panes():
            self.paned.forget(pane)
        for pane in order:
            if pane is self.canvas:
                self.paned.add(pane, stretch="always", minsize=320)
            else:
                self.paned.add(pane, stretch="never", minsize=DETAIL_MIN, width=self.detail_width)
        self._pane_order = order

    def remember_detail_width(self, _event=None):
        """After a drag: keep the panel between DETAIL_MIN and DETAIL_MAX_SHARE of the row, and remember it."""
        total = self.paned.winfo_width()
        width = min(max(self.detail.winfo_width(), DETAIL_MIN), int(total * DETAIL_MAX_SHARE))
        if width != self.detail.winfo_width():
            x = width if self.language == "ar" else total - width - int(self.paned.cget("sashwidth"))
            self.paned.sash_place(0, x, 1)
        self.detail_width = width
        self.settings["detail_width"] = width
        save_settings(self.settings)

    def wrap_detail(self, event):
        wrap = max(150, event.width - 34)
        for label in (self.state_label, self.actions_label, self.sound_note, self.supported_label):
            label.configure(wraplength=wrap)

    def update_controls(self):
        current = self.current_path()
        available = self.detector_available()
        if self.kind == "camera" and not self.cameras:
            self.camera_picker.set(self.t(self.camera_message))
        self.camera_picker.configure(state="readonly" if self.cameras and not self.busy and not self.scanning else "disabled")
        self.file_label.configure(text=self.item_title(current)[:34] if current else "—")
        self.count_label.configure(text=f"{self.photo_index + 1} / {len(self.photo_paths)}")
        for control in (*self.tabs.values(), self.file_button, self.previous_button,
                        self.next_button, *self.stage_buttons.values(), self.person_button, self.restart_button):
            control.state(["disabled"] if self.busy else ["!disabled"])
        if self.scene is not None and self.scene.skip_blocked():
            for control in self.stage_buttons.values():
                control.state(["disabled"])
        for gallery in self.galleries.values():
            gallery.other_button.state(["disabled"] if self.busy else ["!disabled"])
        self.model_picker.configure(state="disabled" if self.busy or self.scene is not None else "readonly")
        self.refresh_button.state(["disabled"] if self.busy or self.scanning else ["!disabled"])
        valid = (self.camera_picker.current() >= 0 and not self.scanning) if self.kind == "camera" else bool(current)
        allow = self.notice != "stopping" if self.busy else valid and available
        self.start_button.state(["!disabled"] if allow else ["disabled"])
        message = self.t(self.notice if available else self.missing_detector_key())
        if self.error:
            message += "  " + self.error
        self.message.configure(text=message)

    def detector_available_for(self, key):
        return all(path.is_file() for path in self.detector_assets[key])

    def detector_available(self):
        return self.detector_available_for(self.detector)

    def missing_detector_key(self):
        return {"yoloe": "model_missing", "world_pair": "pair_missing",
                "round2": "round2_missing", "hybrid": "hybrid_missing",
                "stock_round2": "stock_round2_missing"}[self.detector]

    def select_detector(self, _event=None):
        index = self.model_picker.current()
        if not self.busy and index >= 0:
            self.detector = self.visible_detectors[index]
            self.result, self.notice, self.error = None, "ready", ""
            self.update_text()

    def select_source(self, kind):
        if self.busy or (kind == self.kind and (kind == "camera" or self.view == "gallery")):
            return
        self.clear_scene()
        self.kind, self.result = kind, None
        self.view = "stage" if kind == "camera" else "gallery"
        self.notice, self.error = "ready", ""
        self.update_text()

    # ------------------------------------------------------------------ demo library
    def pick_library_item(self, item):
        if self.busy:
            return
        self.clear_scene()
        self.library_item, self.view, self.result = item, "stage", None
        self.notice, self.error = "ready", ""
        if item["kind"] == "photo":
            self.kind, self.photo_paths, self.photo_index = "photos", [item["path"]], 0
        else:
            self.kind, self.video_path = "video", item["path"]
        self.update_text()
        self.start_or_stop()

    def back_to_library(self):
        if self.busy:
            # A video (or an analysis) is running: stop it first; the library opens when it has stopped.
            self.return_to_gallery = True
            self.stop()
            return
        self.clear_scene()
        self.view, self.result, self.notice, self.error = "gallery", None, "ready", ""
        self.update_text()

    def item_title(self, path):
        item = self.library_item
        if item is not None and item["path"] == path:
            return item["title"][int(self.language == "en")]
        return path.name if path else "—"

    # ------------------------------------------------------------------ demo scenes (photos)
    def clear_scene(self):
        self.skip_message = ""
        self.scene, self.scene_region, self.scene_paused = None, None, False
        self.sound.stop()

    def start_scene(self, prepared, region, detections):
        self.scene = ScenarioPlayer(self.engine, prepared, detections, load_person_cutout()[0])
        # Show the whole frame: cropping to the photo would cut the on-screen banners and the alert text.
        self.scene_region, self.scene_paused, self.scene_carry = np.s_[:, :], False, 0.0
        self.scene_clock = monotonic()
        self.show_scene()

    def show_scene(self):
        scene = self.scene
        if scene is None:
            return
        self.result = RenderedFrame(scene.image[self.scene_region], scene.result, self.detector, None,
                                    scene.result.status)
        self.sound.sync(() if self.scene_paused else scene.result.actions)
        self.update_scene_bar()
        self.update_result()
        self.redraw()

    def scene_tick(self):
        now = monotonic()
        if self.scene is not None and not self.scene_paused and not self.busy:
            self.scene_carry += min(0.25, now - self.scene_clock) * self.scene_speed
            steps = int(self.scene_carry / STEP)
            if steps:
                self.scene.advance(steps * STEP)
                self.scene_carry -= steps * STEP
                self.show_scene()
        self.scene_clock = now
        self.root.after(SCENE_TICK_MS, self.scene_tick)

    def skip_scene(self, stage):
        if self.scene is None or self.busy:
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            reached = self.scene.skip_to(stage)
        finally:
            self.root.configure(cursor="")
        self.skip_message = "" if reached else "skip_failed"
        self.scene_paused, self.scene_carry = False, 0.0
        self.update_text()
        self.show_scene()

    def toggle_person(self):
        if self.scene is not None and not self.busy:
            self.scene.set_person(not self.scene.person)
            self.skip_message = ""
            self.update_controls()
            self.show_scene()

    def restart_scene(self):
        if self.scene is not None and not self.busy:
            self.scene.reset()
            self.skip_message = ""
            self.scene_paused, self.scene_carry = False, 0.0
            self.update_text()
            self.show_scene()

    def cycle_speed(self):
        self.scene_speed = SPEEDS[(SPEEDS.index(self.scene_speed) + 1) % len(SPEEDS)]
        self.update_scene_bar()

    def scene_stage(self):
        scene = self.scene
        if scene is None:
            return None
        stage = scene.stage()
        if stage:
            return stage
        status = scene.result.status if scene.result else "searching"
        return status if status in ("confirming", "birds", "animal", "safety") else "searching"

    def update_scene_bar(self):
        show = self.scene is not None and self.view == "stage"
        if not show:
            self.scene_bar.pack_forget()
            return
        if not self.scene_bar.winfo_ismapped():
            self.scene_bar.pack(fill="x", side="bottom", pady=(8, 0), before=self.content)
        natural = "right" if self.language == "ar" else "left"
        anchor = "e" if natural == "right" else "w"
        stage = self.scene_stage()
        children = [self.skip_label, *self.stage_buttons.values(), self.person_button, self.restart_button,
                    self.speed_button]
        for widget in children:
            widget.pack_forget()
        self.skip_label.configure(text=self.t("skip_to"))
        self.skip_label.pack(side=natural, padx=(0, 6) if natural == "left" else (6, 0))
        # Two rows so every button fits at the smallest window size (Codex C3): the five ladder stages on the
        # first row; left/returned with person, restart and speed on the second.
        for key, button in self.stage_buttons.items():
            button.configure(text=self.t(f"stage_{key}"),
                             style="Primary.TButton" if key == stage else "SF.TButton")
            button.pack(in_=self.scene_row if key in ("ultrasonic", "sound", "light", "water", "report")
                        else self.scene_row2, side=natural, padx=2)
            button.lift()                     # created before the second row: keep it above that frame
        self.person_button.configure(text=self.t("person_off" if self.scene.person else "person_on"),
                                     style="Primary.TButton" if self.scene.person else "SF.TButton")
        self.person_button.pack(side=natural, padx=2)
        self.restart_button.configure(text=self.t("restart"))
        self.restart_button.pack(side=natural, padx=2)
        self.speed_button.configure(text=f'{self.t("speed")} ×{self.scene_speed}')
        self.speed_button.pack(side=natural, padx=2)
        key = {"safety": "person", "person": "person"}.get(stage, stage)
        text = self.t(f"explain_{key}")
        blocked = self.scene.skip_blocked()
        note = self.skip_message or (f"skip_{blocked}" if blocked else "")
        if note:
            text += "\n" + self.t(note)
        self.explain_label.configure(text=text, anchor=anchor, justify=natural)
        self.report_label.pack_forget()
        result = self.scene.result
        if result is not None and "report" in result.actions:
            text = self.t("report_text").format(n=max(1, len(self.scene.primates)), r=self.scene.ladder.sprays)
            self.report_label.configure(text=text, anchor=anchor, justify=natural)
            self.report_label.pack(fill="x", pady=(6, 0), before=self.demo_label)
        self.demo_label.configure(text=self.t("scene_demo"), anchor=anchor, justify=natural)

    def refresh_cameras(self):
        if self.scanning or self.busy:
            return
        self.scanning = True
        self.camera_message = "scanning"
        self.update_controls()

        def scan():
            try:
                cameras = discover_cameras()
                self.events.put(("cameras", (cameras, camo_state(cameras), False)))
            except (OSError, AttributeError) as exc:
                self.events.put(("cameras", ([], camo_state([]), True)))
                self.events.put(("notice", ("scan_failed", str(exc))))

        Thread(target=scan, daemon=True).start()

    def accept_cameras(self, cameras, studio, failed):
        previous = self.camera_picker.current()
        selected = self.cameras[previous].identity if 0 <= previous < len(self.cameras) else None
        self.cameras, self.camo_message, self.scanning = cameras, studio, False
        self.camera_message = "scan_failed" if failed else "no_cameras"
        counts = Counter(c.name for c in cameras)
        self.camera_picker.configure(values=[f"{c.name} ({c.index + 1})" if counts[c.name] > 1 else c.name
                                             for c in cameras])
        if cameras:
            index = next((i for i, c in enumerate(cameras) if c.identity == selected), 0)
            self.camera_picker.current(index)
        self.update_text()

    def current_path(self):
        if self.kind == "photos" and self.photo_paths:
            return self.photo_paths[self.photo_index]
        return self.video_path if self.kind == "video" else None

    def choose_files(self):
        if self.kind == "photos":
            values = filedialog.askopenfilenames(parent=self.root, title=self.t("choose_photos"),
                      filetypes=[(self.t("photos"), "*.jpg *.jpeg *.png *.bmp *.webp"), ("*", "*")])
            if values:
                self.photo_paths, self.photo_index = [Path(item) for item in values], 0
            else:
                return
        else:
            value = filedialog.askopenfilename(parent=self.root, title=self.t("choose_video"),
                    filetypes=[(self.t("video"), "*.mp4 *.avi *.mov *.mkv *.webm"), ("*", "*")])
            if value:
                self.video_path = Path(value)
            else:
                return
        # "Other": a file of the user's own. It opens on the stage and starts at once.
        self.clear_scene()
        self.library_item, self.view = None, "stage"
        self.result, self.notice, self.error = None, "ready", ""
        self.update_text()
        self.start_or_stop()

    def move_photo(self, direction):
        if not self.busy and len(self.photo_paths) > 1:
            self.photo_index = (self.photo_index + direction) % len(self.photo_paths)
            self.clear_scene()
            self.start_or_stop()

    def publish(self, frame):
        try:
            self.frames.put_nowait(frame)
        except Full:
            try:
                self.frames.get_nowait()
            except Empty:
                pass
            self.frames.put_nowait(frame)

    def start_or_stop(self):
        if self.busy:
            self.stop()
            return
        if self.kind == "photos" and self.scene is not None:
            # A demo scene plays in this window: Start/Stop pauses and resumes it.
            self.scene_paused = not self.scene_paused
            self.scene_clock = monotonic()
            self.update_text()
            self.show_scene()
            return
        if self.kind == "photos":
            self.start_scene_analysis()
            return
        if self.kind == "camera":
            index = self.camera_picker.current()
            source = self.cameras[index] if 0 <= index < len(self.cameras) else None
        else:
            source = self.current_path()
        if source is None or not self.detector_available():
            return
        kind, detector = self.kind, self.detector
        self.stop_event.clear()
        self.busy, self.result, self.notice, self.error = True, None, "loading", ""
        self.update_text()

        def worker():
            try:
                reason = run_source(self.engine, kind, source, detector, self.cache, self.stop_event,
                                    self.publish, lambda key: self.events.put(("notice", (key, ""))),
                                    self.sound)
                self.events.put(("done", (reason or "ready", "")))
            except SourceError as exc:
                self.events.put(("done", (str(exc), "")))
            except (Exception, SystemExit) as exc:
                self.events.put(("done", ("process_failed", str(exc))))

        Thread(target=worker, daemon=True).start()

    def start_scene_analysis(self):
        path = self.current_path()
        if path is None or not self.detector_available():
            return
        detector = self.detector
        self.stop_event.clear()
        self.busy, self.result, self.notice, self.error = True, None, "analyzing", ""
        self.update_text()

        def worker():
            try:
                notice = lambda key: self.events.put(("notice", (key, "")))
                prepared, region, detections = analyze_scene(self.engine, path, detector, self.cache, notice)
                if not self.stop_event.is_set():
                    self.events.put(("scene", (path, prepared, region, detections)))
                self.events.put(("done", ("ready", "")))
            except SourceError as exc:
                self.events.put(("done", (str(exc), "")))
            except (Exception, SystemExit) as exc:
                self.events.put(("done", ("process_failed", str(exc))))

        Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.busy:
            self.stop_event.set()
            self.notice = "stopping"
            self.update_controls()

    def receive_frame(self):
        try:
            frame = self.frames.get_nowait()
        except Empty:
            return
        if self.busy and not self.stop_event.is_set():
            self.result = frame
            if self.notice == "loading":
                self.notice = "ready"
                self.update_controls()
            self.update_result()
            self.redraw()

    def poll(self):
        self.receive_frame()
        while True:
            try:
                event, payload = self.events.get_nowait()
            except Empty:
                break
            if event == "cameras":
                self.accept_cameras(*payload)
            elif event == "scene":
                path, prepared, region, detections = payload
                if self.kind == "photos" and path == self.current_path():
                    self.start_scene(prepared, region, detections)
            elif event == "done":
                self.receive_frame()
                self.busy = False
                self.notice, self.error = payload
                # An end or manual stop must extinguish the on-screen spray.
                if self.result and (self.kind == "camera" or self.result.result.spraying):
                    self.result = None
                if self.return_to_gallery:
                    self.return_to_gallery = False
                    self.back_to_library()
                    continue
                self.update_text()
            elif self.notice != "stopping":
                self.notice, self.error = payload
                self.update_controls()
        self.root.after(25, self.poll)

    def update_result(self):
        p, output = self.colors, self.result
        status = output.status if output else self.notice
        if self.scene is not None and self.scene_paused:
            status = "scene_paused"             # a paused scene never shows a live spray or deterrent (Codex C4)
        if not self.detector_available():
            status = self.missing_detector_key()
        tone = status in {"safety", "lost", "camera_failed", "video_failed", "photo_failed", "process_failed",
                          "model_missing", "pair_missing", "round2_missing", "hybrid_missing",
                          "stock_round2_missing"}
        text = self.t(status)
        if status == "animal" and output:
            # Farm animals: show only that the animal was recognized and its name.
            names = dict.fromkeys(self.t(d[6]) for d in output.result.detections if d[6] in self.engine.LIVESTOCK_LABELS)
            text = f'{text}: {" · ".join(names)}'
        if status == "away" and output:
            text = f'{text} · {self.t("return_window")} {self.engine.countdown_text(output.result.window_left)}'
        self.state_label.configure(text=text, bg=p["warn_bg" if tone else "chip"],
                                   fg=p["warn" if tone else "ink"])
        live = self.busy or (self.scene is not None and not self.scene_paused)
        actions = output.result.actions if output and live else ()
        self.actions_label.configure(
            text=f'{self.t("deterrence")}: ' + (" · ".join(self.t(f"act_{a}") for a in actions) or self.t("none")))
        fps = f"{output.fps:.1f}" if output and output.fps is not None else "—"
        self.rate_label.configure(text=f'{self.t("rate")}  {fps}')
        spray = self.t("on" if output and output.result.spraying and live else "off")
        sprayers = output.result.sprayers if output and live else 0
        extra = f'  ·  {self.t("sprayers")} {sprayers}' if sprayers else ""
        self.spray_label.configure(text=f'{self.t("sprayer")}  {spray}{extra}')
        detections = output.result.detections if output else ()
        self.table_heading.configure(text=f'{self.t("detections")}  {len(detections)}')
        for i, (name, confidence) in enumerate(self.rows):
            if i < len(detections):
                detection = detections[i]
                name.configure(text=self.t(detection[6]))
                confidence.configure(text=f"{detection[4]:.0%}")
            else:
                name.configure(text=self.t("no_detections") if i == 0 and output else "")
                confidence.configure(text="")

    def redraw(self, _event=None):
        if not hasattr(self, "colors"):
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.delete("all")
        if width < 10 or height < 10:
            return
        if self.result is None:
            text = self.t("analyzing" if self.notice == "analyzing" else "source_hint")
            self.canvas.create_text(width // 2, height // 2 - 40, text=text,
                                    fill="#d3e9db", font=("Segoe UI", 13), width=width - 30)
            self.canvas.create_text(width // 2, height // 2 + 30,
                                    text=f'{self.t("supported")}\n{self.t("supported_list")}', justify="center",
                                    fill="#9fd4b4", font=("Segoe UI", 11), width=width - 30)
            return
        frame = self.result.image
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        size = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._tk_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(width // 2, height // 2, image=self._tk_image)
        self.draw_labels(self.result.result.detections, scale, (width - size[0]) // 2, (height - size[1]) // 2)
        if self.scene is not None and self.scene_paused:
            # Mark the frozen frame so a painted spray is not read as a live one (Codex C4).
            self.canvas.create_rectangle(0, 0, width, 44, fill="#000000", stipple="gray50", outline="")
            self.canvas.create_text(width // 2, 22, text=self.t("paused_overlay"), fill="#ffd27a",
                                    font=("Segoe UI", 13, "bold"))

    LABEL_COLORS = {"monkey": ("#e63946", "#ffffff"), "baboon": ("#e63946", "#ffffff"),
                    "bird": ("#ffd60a", "#111111"), "person": ("#3cc83c", "#111111")}

    def draw_labels(self, detections, scale, ox, oy):
        """Readable class names at screen size (owner request 2026-12-16). The engine's own small labels on the
        frame shrink with the picture; these are drawn on the canvas instead, in the interface language."""
        for det in detections:
            name = det[6]
            fill, ink = self.LABEL_COLORS.get(name, ("#00c8e6", "#111111"))
            x, y = ox + det[0] * scale, oy + det[1] * scale
            font = ("Segoe UI", 12, "bold")
            # Name and number are two separate texts: Tk's mixed Arabic/number ordering jumbles "84%".
            first, second = (f"{det[4]:.0%}", self.t(name)) if self.language == "ar" else (self.t(name), f"{det[4]:.0%}")
            left = self.canvas.create_text(x + 6, y - 4, text=first, anchor="sw", fill=ink, font=font)
            right = self.canvas.create_text(self.canvas.bbox(left)[2] + 8, y - 4, text=second, anchor="sw",
                                            fill=ink, font=font)
            x1, y1, _, y2 = self.canvas.bbox(left)
            x2 = self.canvas.bbox(right)[2]
            # Keep the whole label inside the canvas (Codex C9): shift it left when it would pass the right edge,
            # and right when it would pass the left edge (the label is wider than the box on narrow windows).
            canvas_width = self.canvas.winfo_width()
            shift = 0
            if x2 + 6 > canvas_width:
                shift = canvas_width - (x2 + 6)
            if x1 - 6 + shift < 0:
                shift = 6 - x1
            if shift:
                for item in (left, right):
                    self.canvas.move(item, shift, 0)
                x1, x2 = x1 + shift, x2 + shift
            if y1 < 2:                               # no room above the box: put the label just inside it
                for item in (left, right):
                    self.canvas.move(item, 0, (y2 - y1) + 6)
                y1, y2 = y1 + (y2 - y1) + 6, y2 + (y2 - y1) + 6
            back = self.canvas.create_rectangle(x1 - 6, y1 - 2, x2 + 6, y2 + 2, fill=fill, outline=fill)
            for item in (left, right):
                self.canvas.tag_raise(item, back)

    def toggle_mute(self):
        self.sound.set_muted(not self.sound.muted)
        self.update_text()

    def close(self):
        self.scene = None
        self.stop_event.set()
        self.sound.stop()
        self.root.destroy()


def launch(engine):
    root = tk.Tk()
    SmartFazzaaWindow(root, engine)
    root.mainloop()
