"""Windows-first desktop interface for the existing SmartFazzaa engine."""

import itertools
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


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "weights" / "translation-fixture.avi"
DETECTORS = {"yoloe": "YOLOE-26s", "world_pair": "YOLOv8s-Worldv2 + YOLOv8n"}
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
    "report": ("بلاغ للجهات المختصة · محاكاة", "Report to authorities · simulated"),
    "act_ultrasonic": ("موجات", "Ultrasonic"), "act_sound": ("صوت", "Sound"), "act_light": ("ضوء", "Light"),
    "act_water": ("ماء", "Water"), "act_report": ("بلاغ", "Report"),
    "deterrence": ("الردع الحالي (محاكاة عدا الصوت)", "Active deterrence (simulated except sound)"),
    "none": ("لا يوجد", "None"),
    "mute": ("كتم الصوت", "Mute sound"), "unmute": ("تشغيل الصوت", "Unmute sound"),
    "sound_note": ("ملاحظة: الصوت للاختبار فقط، وهو هادئ عمداً، ومعه زر كتم.",
                   "Note: the sound is for testing only and deliberately quiet. A mute button is provided."),
    "person": ("إنسان", "Person"), "bird": ("طير", "Bird"), "dog": ("كلب", "Dog"),
    "horse": ("حصان", "Horse"), "sheep": ("غنم", "Sheep"), "cow": ("بقرة", "Cow"),
    "baboon": ("بابون", "Baboon"), "monkey": ("قرد", "Monkey"),
    "no_detections": ("ما ظهر أي كشف", "No detections"),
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
            if result.status in {"tracking", "spray", "cooldown", "ultrasonic", "sound", "light", "report"}:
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
        }
        if not self.detector_available():
            self.notice = "model_missing"
        self.theme_widgets = []
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        root.title("SmartFazzaa")
        root.geometry("1050x690")
        root.minsize(760, 545)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.stop())
        self.build()
        self.apply_theme()
        self.update_text()
        self.refresh_cameras()
        self.root.after(25, self.poll)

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
        self.sample_button = self.button(self.toolbar, self.play_sample)
        self.source_bar = self.panel(self.body)
        self.source_bar.pack(fill="x", pady=(0, 4))
        self.camera_picker = ttk.Combobox(self.source_bar, state="disabled", width=24,
                                          style="SF.TCombobox", exportselection=False)
        self.refresh_button = self.button(self.source_bar, self.refresh_cameras)
        self.file_button = self.button(self.source_bar, self.choose_files)
        self.file_label = self.label(self.source_bar, "bg", "muted", 10, width=24)
        self.start_button = self.button(self.source_bar, self.start_or_stop, "Primary.TButton")
        self.camo_hint = self.label(self.body, "bg", "muted", 10)
        self.camo_hint.pack(fill="x", pady=(0, 8))

        self.content = self.panel(self.body)
        self.content.pack(fill="both", expand=True)
        self.content.grid_rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self.content, highlightthickness=0, width=540, height=340)
        self.canvas.bind("<Configure>", self.redraw)
        self.detail = self.panel(self.content, "panel", padx=14, pady=12, highlightthickness=1)
        self.heading = self.label(self.detail, size=13, bold=True)
        self.heading.pack(fill="x")
        self.state_label = self.label(self.detail, size=11, bold=True, pady=7, wraplength=227)
        self.state_label.pack(fill="x", pady=(8, 8))
        self.model_label = self.label(self.detail, tone="muted", size=9)
        self.model_label.pack(fill="x")
        self.model_picker = ttk.Combobox(self.detail, state="readonly", values=tuple(DETECTORS.values()),
                                          width=28, style="SF.TCombobox", exportselection=False)
        self.model_picker.current(0)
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

        self.footer = self.panel(self.body)
        self.footer.pack(fill="x", pady=(8, 0))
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
        self.canvas.configure(bg=p["stage"])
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
        self.theme_button.configure(text=self.t("dark" if self.theme == "light" else "light"))
        self.language_button.pack(side=opposite)
        self.theme_button.pack(side=opposite, padx=6)
        for kind, tab in self.tabs.items():
            tab.pack_forget()
            tab.configure(text=self.t(kind), style="Selected.TButton" if kind == self.kind else "SF.TButton")
            tab.pack(side=natural, padx=3)
        self.sample_button.pack_forget()
        self.sample_button.configure(text=self.t("example"))
        if SAMPLE.is_file():
            self.sample_button.pack(side=opposite)
        for widget in (self.camera_picker, self.refresh_button, self.file_button, self.file_label, self.start_button):
            widget.pack_forget()
        if self.kind == "camera":
            self.camera_picker.pack(side=natural, padx=3)
            self.refresh_button.configure(text=self.t("refresh"))
            self.refresh_button.pack(side=natural, padx=3)
        else:
            self.file_button.configure(text=self.t("choose_photos" if self.kind == "photos" else "choose_video"))
            self.file_button.pack(side=natural, padx=3)
            self.file_label.pack(side=natural, padx=6)
        self.start_button.configure(text=self.t("stop" if self.busy else "start"))
        self.start_button.pack(side=opposite)
        self.camo_hint.configure(text=(self.t(self.camo_message) if self.kind == "camera" and self.camo_message else ""),
                                 anchor=anchor)

        stage_column = int(self.language == "ar")
        self.content.grid_columnconfigure(stage_column, weight=1, minsize=0)
        self.content.grid_columnconfigure(1-stage_column, weight=0, minsize=242)
        self.canvas.grid(row=0, column=stage_column, sticky="nsew")
        self.detail.grid(row=0, column=1-stage_column, sticky="nsew",
                         padx=(0, 12) if stage_column else (12, 0))
        for key, label in (("details", self.heading), ("model", self.model_label), ("detections", self.table_heading)):
            label.configure(text=self.t(key), anchor=anchor)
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
        self.update_controls()
        self.update_result()
        self.redraw()

    def update_controls(self):
        current = self.current_path()
        available = self.detector_available()
        if self.kind == "camera" and not self.cameras:
            self.camera_picker.set(self.t(self.camera_message))
        self.camera_picker.configure(state="readonly" if self.cameras and not self.busy and not self.scanning else "disabled")
        self.file_label.configure(text=(current.name[:23] if current else "—"))
        self.count_label.configure(text=f"{self.photo_index + 1} / {len(self.photo_paths)}")
        for control in (*self.tabs.values(), self.file_button, self.previous_button, self.next_button, self.sample_button):
            control.state(["disabled"] if self.busy else ["!disabled"])
        self.model_picker.configure(state="disabled" if self.busy else "readonly")
        self.sample_button.state(["!disabled"] if available and not self.busy else ["disabled"])
        self.refresh_button.state(["disabled"] if self.busy or self.scanning else ["!disabled"])
        valid = (self.camera_picker.current() >= 0 and not self.scanning) if self.kind == "camera" else bool(current)
        allow = self.notice != "stopping" if self.busy else valid and available
        self.start_button.state(["!disabled"] if allow else ["disabled"])
        message = self.t(self.notice if available else self.missing_detector_key())
        if self.error:
            message += "  " + self.error
        self.message.configure(text=message)

    def detector_available(self):
        return all(path.is_file() for path in self.detector_assets[self.detector])

    def missing_detector_key(self):
        return "model_missing" if self.detector == "yoloe" else "pair_missing"

    def select_detector(self, _event=None):
        index = self.model_picker.current()
        if not self.busy and index >= 0:
            self.detector = tuple(DETECTORS)[index]
            self.result, self.notice, self.error = None, "ready", ""
            self.update_text()

    def select_source(self, kind):
        if self.busy or kind == self.kind:
            return
        self.kind, self.result = kind, None
        self.notice, self.error = "ready", ""
        self.update_text()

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
        self.result, self.notice, self.error = None, "ready", ""
        self.update_text()

    def move_photo(self, direction):
        if not self.busy and len(self.photo_paths) > 1:
            self.photo_index = (self.photo_index + direction) % len(self.photo_paths)
            self.start_or_stop()

    def play_sample(self):
        if not self.busy and SAMPLE.is_file():
            self.kind, self.video_path = "video", SAMPLE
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
            elif event == "done":
                self.receive_frame()
                self.busy = False
                self.notice, self.error = payload
                # An end or manual stop must extinguish the on-screen spray.
                if self.result and (self.kind == "camera" or self.result.result.spraying):
                    self.result = None
                self.update_text()
            elif self.notice != "stopping":
                self.notice, self.error = payload
                self.update_controls()
        self.root.after(25, self.poll)

    def update_result(self):
        p, output = self.colors, self.result
        status = output.status if output else self.notice
        if not self.detector_available():
            status = self.missing_detector_key()
        tone = status in {"safety", "lost", "camera_failed", "video_failed", "photo_failed", "process_failed",
                          "model_missing", "pair_missing"}
        text = self.t(status)
        if status == "animal" and output:
            # Farm animals: show only that the animal was recognized and its name.
            names = dict.fromkeys(self.t(d[6]) for d in output.result.detections if d[6] in self.engine.LIVESTOCK.values())
            text = f'{text}: {" · ".join(names)}'
        self.state_label.configure(text=text, bg=p["warn_bg" if tone else "chip"],
                                   fg=p["warn" if tone else "ink"])
        actions = output.result.actions if output and self.busy else ()
        self.actions_label.configure(
            text=f'{self.t("deterrence")}: ' + (" · ".join(self.t(f"act_{a}") for a in actions) or self.t("none")))
        fps = f"{output.fps:.1f}" if output and output.fps is not None else "—"
        self.rate_label.configure(text=f'{self.t("rate")}  {fps}')
        spray = self.t("on" if output and output.result.spraying and self.busy else "off")
        self.spray_label.configure(text=f'{self.t("sprayer")}  {spray}')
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
            self.canvas.create_text(width // 2, height // 2, text=self.t("source_hint"),
                                    fill="#d3e9db", font=("Segoe UI", 13), width=width - 30)
            return
        frame = self.result.image
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        size = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._tk_image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(width // 2, height // 2, image=self._tk_image)

    def toggle_mute(self):
        self.sound.set_muted(not self.sound.muted)
        self.update_text()

    def close(self):
        self.stop_event.set()
        self.sound.stop()
        self.root.destroy()


def launch(engine):
    root = tk.Tk()
    SmartFazzaaWindow(root, engine)
    root.mainloop()
