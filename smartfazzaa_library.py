"""Demo library for the desktop app: a gallery of checked photos and videos (display only).

The items, their licenses and their check results live in demo_library/library.json, written by
demo_library/tools/build_library.py. Files the user picks with "Other" never enter this list.
"""

import json
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
LIBRARY_DIR = ROOT / "demo_library"
LIBRARY_FILE = LIBRARY_DIR / "library.json"
CARD_W, CARD_H = 248, 214          # fixed slot per card, so a hovered card grows without moving the others
THUMB = (212, 119)                 # normal thumbnail (16:9)
THUMB_HOVER = (236, 133)           # hovered thumbnail, about 11% larger
PREVIEW_MS = 110                   # hover preview: one frame every 110 ms


def load_library(path=LIBRARY_FILE):
    """Items whose files exist, in the file's order. A missing or broken file gives an empty library."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return []
    # A file with the wrong shape is treated like a missing one (Codex C7).
    entries = data.get("items") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    base = Path(path).parent
    items = []
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("file"), str) or not item["file"]:
            continue
        title, note = item.get("title"), item.get("note", ["", ""])
        pair = lambda value: isinstance(value, list) and len(value) == 2 and all(isinstance(v, str) for v in value)
        previews = item.get("previews", [])
        # Every nested field is checked (Codex C10): two strings for title and note, strings for the paths.
        if not (pair(title) and pair(note)) or not isinstance(item.get("thumb", ""), str):
            continue
        if not isinstance(previews, list) or not all(isinstance(p, str) for p in previews):
            continue
        if item.get("duration") is not None and not isinstance(item["duration"], (int, float)):
            continue
        media = base / item["file"]
        if item.get("kind") in ("photo", "video") and media.is_file():
            items.append(dict(item, note=note, credit=item.get("credit") if isinstance(item.get("credit"), dict) else {},
                              path=media, thumb_path=base / item.get("thumb", ""),
                              preview_paths=[base / p for p in item.get("previews", [])]))
    return items


def load_person_cutout(path=LIBRARY_FILE):
    """(BGR image or None, credit dict) of the person photo used as the simulated person in demo scenes."""
    try:
        entry = json.loads(Path(path).read_text(encoding="utf8")).get("person_cutout")
        image_path = Path(path).parent / entry["file"]
        image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        return image, entry.get("credit") or {}
    except (OSError, ValueError, AttributeError, TypeError, KeyError, cv2.error):
        return None, {}


def _fit(path, size):
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.LANCZOS)
    canvas = Image.new("RGB", size, (21, 40, 32))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


class LibraryGallery:
    """Scrollable card grid. `window` is the SmartFazzaaWindow (colors, copy, painting helpers)."""

    def __init__(self, window, parent, kind, on_pick, on_other, on_camera=None):
        self.window, self.kind = window, kind            # kind: "photo" or "video"
        self.on_pick, self.on_other = on_pick, on_other
        self.items = [item for item in load_library() if item["kind"] == kind]
        self.frame = window.panel(parent)
        self.header = window.panel(self.frame)
        self.header.pack(fill="x", pady=(0, 6))
        self.title = window.label(self.header, "bg", "ink", 13, True)
        self.note = window.label(self.header, "bg", "muted", 9)
        self.other_button = window.button(self.header, on_other, "Primary.TButton")
        self.credits_button = window.button(self.header, self.show_credits)
        self.camera_button = window.button(self.header, on_camera or (lambda: None))
        self.canvas = window.paint(tk.Canvas(self.frame, highlightthickness=0, bd=0), "bg")
        self.scroll = tk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.scroll.pack(side="right", fill="y")
        self.canvas.pack(fill="both", expand=True)
        self.inner = window.panel(self.canvas)
        self.window_id = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self.layout)
        for widget in (self.canvas, self.inner):
            widget.bind("<MouseWheel>", self.wheel)
        self.empty = window.label(self.inner, "bg", "muted", 11)
        self.cards, self.columns, self.hovered = [], 0, None
        self.images = {}                                 # PhotoImage cache: keep references alive
        self.preview_job = None
        for item in self.items:
            self.cards.append(self.make_card(item))

    # ------------------------------------------------------------------ cards
    def photo(self, path, size):
        key = (str(path), size)
        if key not in self.images:
            try:
                self.images[key] = ImageTk.PhotoImage(_fit(path, size))
            except (OSError, ValueError):
                self.images[key] = ImageTk.PhotoImage(Image.new("RGB", size, (21, 40, 32)))
        return self.images[key]

    def make_card(self, item):
        w = self.window
        slot = w.panel(self.inner, width=CARD_W, height=CARD_H)
        slot.pack_propagate(False)
        slot.grid_propagate(False)
        card = w.panel(slot, "panel", highlightthickness=1, cursor="hand2")
        card.place(relx=0.5, y=10, anchor="n", width=THUMB[0] + 12, height=CARD_H - 14)
        picture = tk.Label(card, bd=0, cursor="hand2", image=self.photo(item["thumb_path"], THUMB))
        w.paint(picture, "panel")
        picture.pack(pady=(6, 4))
        title = w.label(card, "panel", "ink", 10, True, wraplength=THUMB[0], cursor="hand2")
        title.pack(fill="x", padx=6)
        sub = w.label(card, "panel", "muted", 8, wraplength=THUMB[0], cursor="hand2")
        sub.pack(fill="x", padx=6)
        entry = dict(item=item, slot=slot, card=card, picture=picture, title=title, sub=sub, frame=0)
        for widget in (slot, card, picture, title, sub):
            widget.bind("<Enter>", lambda _e, c=entry: self.enter(c))
            widget.bind("<Leave>", lambda e, c=entry: self.leave(c, e))
            widget.bind("<Button-1>", lambda _e, c=entry: self.on_pick(c["item"]))
            widget.bind("<MouseWheel>", self.wheel)
        return entry

    def enter(self, entry):
        if self.hovered is not entry:
            if self.hovered is not None:
                self.reset(self.hovered)
            self.hovered = entry
            entry["card"].place_configure(y=0, width=THUMB_HOVER[0] + 12, height=CARD_H - 2)
            entry["card"].configure(highlightbackground=self.window.colors["accent"], highlightthickness=2)
            entry["picture"].configure(image=self.photo(entry["item"]["thumb_path"], THUMB_HOVER))
            entry["frame"] = 0
            if self.kind == "video" and entry["item"]["preview_paths"]:
                self.animate()

    def leave(self, entry, event):
        # <Leave> also fires when the pointer moves onto a child of the card: ignore that case.
        x, y = event.widget.winfo_pointerxy()
        inside = entry["slot"].winfo_containing(x, y)
        while inside is not None:
            if inside is entry["slot"]:
                return
            inside = inside.master
        self.reset(entry)
        if self.hovered is entry:
            self.hovered = None

    def reset(self, entry):
        if self.preview_job is not None:
            self.frame.after_cancel(self.preview_job)
            self.preview_job = None
        entry["card"].place_configure(y=10, width=THUMB[0] + 12, height=CARD_H - 14)
        entry["card"].configure(highlightbackground=self.window.colors["edge"], highlightthickness=1)
        entry["picture"].configure(image=self.photo(entry["item"]["thumb_path"], THUMB))

    def stop_hover(self):
        """Stop any hover preview and shrink the hovered card (the gallery is being hidden)."""
        if self.hovered is not None:
            self.reset(self.hovered)
            self.hovered = None

    def animate(self):
        entry = self.hovered
        if entry is None:
            return
        frames = entry["item"]["preview_paths"]
        entry["picture"].configure(image=self.photo(frames[entry["frame"] % len(frames)], THUMB_HOVER))
        entry["frame"] += 1
        self.preview_job = self.frame.after(PREVIEW_MS, self.animate)

    # ------------------------------------------------------------------ layout and text
    def layout(self, _event=None):
        width = max(1, self.canvas.winfo_width())
        self.canvas.itemconfigure(self.window_id, width=width)
        columns = max(1, width // CARD_W)
        rtl = self.window.language == "ar"
        for i, entry in enumerate(self.cards):
            row, col = divmod(i, columns)
            entry["slot"].grid(row=row, column=(columns - 1 - col) if rtl else col, padx=2, pady=2)
        for col in range(max(columns, self.columns) + 1):
            self.inner.grid_columnconfigure(col, weight=0)
        self.columns = columns
        if not self.cards:
            self.empty.grid(row=0, column=0, padx=20, pady=30)

    def update_text(self):
        w = self.window
        rtl = w.language == "ar"
        side, other = ("right", "left") if rtl else ("left", "right")
        index = int(not rtl)
        for widget in (self.title, self.note, self.other_button, self.camera_button, self.credits_button):
            widget.pack_forget()
        self.title.configure(text=w.t("photo_library" if self.kind == "photo" else "video_library"))
        self.note.configure(text=w.t("library_note"), wraplength=520, justify=side)
        self.other_button.configure(text=w.t("other"))
        self.camera_button.configure(text=w.t("try_camera"))
        self.credits_button.configure(text=w.t("credits"))
        self.title.pack(side=side)
        self.note.pack(side=side, padx=12)
        self.other_button.pack(side=other)
        self.camera_button.pack(side=other, padx=(6, 0) if other == "right" else (0, 6))
        self.credits_button.pack(side=other, padx=6)
        self.empty.configure(text=w.t("library_empty"))
        self.scroll.pack_forget()
        self.scroll.pack(side="left" if rtl else "right", fill="y", before=self.canvas)
        for entry in self.cards:
            item = entry["item"]
            entry["title"].configure(text=item["title"][index], justify="center")
            sub = item["note"][index]
            if self.kind == "video" and item.get("duration"):
                seconds = int(round(item["duration"]))
                sub = f"{seconds // 60}:{seconds % 60:02d} · {sub}"
            entry["sub"].configure(text=sub, justify="center")
        self.layout()

    def wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def show_credits(self):
        w = self.window
        p, rtl = w.colors, w.language == "ar"
        dialog = tk.Toplevel(w.root)
        dialog.title(w.t("credits"))
        dialog.transient(w.root)
        dialog.configure(background=p["panel"], padx=14, pady=12)
        text = tk.Text(dialog, width=92, height=22, wrap="word", bg=p["panel"], fg=p["ink"],
                       font=("Segoe UI", 9), relief="flat")
        index = int(not rtl)
        for item in self.items:
            credit = item.get("credit", {})
            text.insert("end", f'{item["title"][index]}\n', ("title",))
            # A clip built from several photos lists each source on its own line (Codex C8).
            for part in credit.get("parts") or [credit]:
                text.insert("end", f'  {part.get("author") or "—"} · {part.get("license") or "—"}\n'
                                   f'  {part.get("page") or part.get("source") or ""}\n')
            text.insert("end", "\n")
        _, person_credit = load_person_cutout()
        if person_credit:
            text.insert("end", ("الشخص في المشاهد التوضيحية (محاكاة)\n", "Person in the demo scenes (simulated)\n")[index],
                        ("title",))
            text.insert("end", f'  {person_credit.get("author") or "—"} · {person_credit.get("license") or "—"}\n'
                               f'  {person_credit.get("page") or ""}\n')
        text.tag_configure("title", font=("Segoe UI", 10, "bold"))
        text.configure(state="disabled")
        text.pack(fill="both", expand=True)
        close = w.button(dialog, dialog.destroy)
        close.configure(text=w.t("close"))
        close.pack(anchor="e" if rtl else "w", pady=(8, 0))
        dialog.bind("<Escape>", lambda _e: dialog.destroy())
