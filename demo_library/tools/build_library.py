"""Build the demo library from the downloaded candidates, keeping only items the default model handles well.

Every candidate is checked with the app's own default detector (YOLO26s pretrained on COCO + YOLO Round 2,
same thresholds as the app) through the app's own code:
  * photo: the expected class is found, with no other class anywhere (no dog/bird/sheep on a monkey, no
    person unless the case is "person");
  * video: the expected class is found, with no wrong class, in at least MIN_VIDEO_GOOD of the checked frames
    of the kept clip (the clip is re-checked after it is written).
The kept items are copied (resized), get thumbnails and hover previews, and are listed in library.json with
their source, author, license and check numbers. These are hand-picked examples to explain the idea, NOT a
measure of the model's accuracy (see FINAL_MODEL_REPORT.md for that).

Run from the project root:  .\\.venv\\Scripts\\python.exe -B demo_library/tools/build_library.py
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
import smartfazzaa_live as engine  # noqa: E402

CANDIDATES = ROOT / "candidates"
LIBRARY = ROOT / "library.json"
REPORT = ROOT / "library_validation.json"
THUMB = (472, 266)
PREVIEW_FRAMES = 16
MIN_PHOTO_CONF = {"monkey": 0.45, "bird": 0.45, "person": 0.60, "sheep": 0.55, "cow": 0.55, "horse": 0.55,
                  "dog": 0.55}
MIN_VIDEO_GOOD = 0.85              # share of checked frames with the right class and no wrong class
CLIP_SECONDS, MAX_SCAN_SECONDS = 12.0, 60.0
PHOTO_QUOTA = {"monkey": 6, "monkey_group": 2, "bird": 3, "sheep": 2, "cow": 2, "horse": 2, "dog": 2,
               "person": 2, "empty": 1}
VIDEO_QUOTA = {"monkey": 5, "bird": 2, "sheep": 2, "cow": 2, "horse": 2, "dog": 2}

TITLES = {
    "monkey": ("قرد وحده", "A monkey alone"),
    "monkey_group": ("مجموعة قرود", "A group of monkeys"),
    "bird": ("طير", "A bird"), "sheep": ("غنم", "Sheep"), "cow": ("أبقار", "Cattle"),
    "horse": ("حصان", "A horse"), "dog": ("كلب", "A dog"), "person": ("إنسان", "A person"),
    "empty": ("مزرعة بدون هدف", "A farm with no target"),
}
SPECIES = (   # matched in order, lower case, against the category / search words and the file title
    ("hamadryas", ("بابون هامادريا", "Hamadryas baboon")), ("anubis", ("بابون الزيتون", "Olive baboon")),
    ("baboon", ("بابون", "Baboon")), ("papio", ("بابون", "Baboon")),
    ("macaque", ("مكاك", "Macaque")), ("macaca", ("مكاك", "Macaque")),
    ("vervet", ("قرد فرفت", "Vervet monkey")), ("chlorocebus", ("قرد فرفت", "Vervet monkey")),
)
MAX_PER_AUTHOR = 2   # variety: at most two photos by the same author in the library
NOTES = {
    "monkey": ("الردع كامل: موجات ← صوت ← ضوء ← ماء ← بلاغ", "Full ladder: ultrasonic → sound → light → water → alert"),
    "monkey_group": ("رشاش لكل قرد، والردع للمجموعة كلها", "One sprayer per monkey, one ladder for the group"),
    "bird": ("صوت + ضوء فقط", "Sound + light only"),
    "person": ("إيقاف أمني فوري", "Instant safety stop"),
    "empty": ("لا هدف، لا ردع", "No target, no deterrent"),
    "livestock": ("يُعرض الاسم فقط، بدون ردع", "Name only, no deterrent"),
}
LIVESTOCK = ("sheep", "cow", "horse", "dog")


def labels(primates, general):
    return [("monkey" if d[6] in engine.PRIMATE_LABELS else d[6], d[4]) for d in primates + general]


def judge(case, primates, general):
    """(ok, score, count): is this a clean example of `case`?"""
    found = labels(primates, general)
    if case == "empty":
        return not found, 1.0 if not found else 0.0, 0
    target = "monkey" if case.startswith("monkey") else case
    right = [c for name, c in found if name == target]
    wrong = [name for name, _ in found if name != target]
    if not right or wrong:
        return False, 0.0, len(right)
    return True, min(right) if case == "monkey_group" else max(right), len(right)


def frame_ok(case, predict, frame):
    primates, general = predict(frame)
    ok, score, count = judge(case, engine.unique_primates(primates), general)
    return ok, score, count


def save_thumb(image_bgr, path):
    image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    image.thumbnail(THUMB, Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=88)


def species_title(case, meta):
    title = TITLES[case]
    if case.startswith("monkey"):
        # A Commons category names the species; a search word does not, so for other sources trust the title only.
        words = (meta.get("title", "") + (" " + meta.get("category", "") if "source" not in meta else "")).lower()
        for key, name in SPECIES:
            if key in words:
                return (f"{title[0]} · {name[0]}", f"{title[1]} · {name[1]}")
    return title


def note(case):
    return NOTES["livestock"] if case in LIVESTOCK else NOTES[case]


def credit(meta):
    return {"source": meta.get("source", "Wikimedia Commons"), "page": meta.get("page"), "author": meta.get("author"),
            "license": meta.get("license"), "license_url": meta.get("license_url"), "original": meta.get("url")}


# ---------------------------------------------------------------------- photos
def build_photos(predict, metas, report):
    picked = {case: [] for case in PHOTO_QUOTA}
    for meta in metas:
        if meta["kind"] != "image":
            continue
        image = cv2.imread(str(ROOT / meta["file"]))
        if image is None or min(image.shape[:2]) < 300:
            continue
        prepared, _ = engine.fit_still_image(image)
        primates, general = predict(prepared)
        primates = engine.unique_primates(primates)
        cases = ["monkey", "monkey_group"] if meta["case"] == "monkey" else [meta["case"]]
        row = {"file": meta["file"], "case": meta["case"], "found": [(n, round(c, 3)) for n, c in labels(primates, general)]}
        for case in cases:
            ok, score, count = judge(case, primates, general)
            if case == "monkey_group":
                ok = ok and count >= 2
            elif case == "monkey":
                ok = ok and count == 1
            if ok and score >= MIN_PHOTO_CONF.get(case.replace("_group", ""), 0):
                picked[case].append((score, meta, image))
                row["accepted_as"] = case
        report["photos"].append(row)
        print("photo", meta["case"], row.get("accepted_as", "-"), row["found"][:4], flush=True)
    items, authors, used = [], {}, set()
    for case, rows in picked.items():
        rows.sort(key=lambda r: -r[0])
        chosen = []
        for row in rows:
            author = (row[1].get("author") or "?").strip().lower()
            if len(chosen) < PHOTO_QUOTA[case] and authors.get(author, 0) < MAX_PER_AUTHOR \
                    and row[1]["file"] not in used:
                chosen.append(row)
                authors[author] = authors.get(author, 0) + 1
                used.add(row[1]["file"])
        for n, (score, meta, image) in enumerate(chosen, 1):
            name = f"{case}_{n:02d}"
            scale = 1600 / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            out = ROOT / "images" / f"{name}.jpg"
            out.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            save_thumb(image, ROOT / "thumbs" / f"{name}.jpg")
            # Re-check the saved copy exactly as the app will read it.
            prepared, _ = engine.fit_still_image(cv2.imread(str(out)))
            ok, rescore, count = frame_ok(case if case != "monkey_group" else "monkey_group", predict, prepared)
            if not ok:
                print("dropped after re-check", name, flush=True)
                out.unlink()
                continue
            items.append({"id": name, "kind": "photo", "case": case, "file": f"images/{name}.jpg",
                          "thumb": f"thumbs/{name}.jpg", "title": species_title(case, meta), "note": note(case),
                          "credit": credit(meta),
                          "check": {"expected": case, "confidence": round(rescore, 3), "count": count,
                                    "wrong_classes": 0}})
    return items


# ---------------------------------------------------------------------- videos
def scan_video(case, predict, path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    every = max(1, int(round(fps / 6)))                     # check about 6 frames per second
    results, index = [], 0
    while index / fps < MAX_SCAN_SECONDS:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if index % every == 0:
            good, score, _ = frame_ok(case, predict, frame)
            results.append((index, good, score))
        index += 1
    capture.release()
    return fps, index, results


def best_window(fps, results, seconds=CLIP_SECONDS):
    if not results:
        return None
    span = int(seconds * fps)
    best = None
    for i, (start, _, _) in enumerate(results):
        window = [r for r in results[i:] if r[0] < start + span]
        if len(window) < 6:
            continue
        share = sum(r[1] for r in window) / len(window)
        # Prefer a window that passes, then the longest one, then the cleanest one.
        key = (share >= MIN_VIDEO_GOOD, window[-1][0] - start, share)
        if best is None or key > best[0]:
            best = (key, start, window[-1][0])
    return best and (best[0][2], best[1], best[2])


def write_clip(path, out, start, end, width=1280):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    writer, frames = None, []
    for _ in range(start, end + 1):
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), min(fps, 30), frame.shape[1::-1])
        writer.write(frame)
        frames.append(frame)
    capture.release()
    if writer is not None:
        writer.release()
    return frames, min(fps, 30)


def finish_video(name, case, frames, fps, predict, title, note_text, credit_info, report, extra=None):
    """Thumbnail, hover previews and the final re-check of the written clip."""
    out = ROOT / "videos" / f"{name}.mp4"
    checked = [frame_ok(case, predict, f) for f in frames[::max(1, int(round(fps / 6)))]]
    share = sum(c[0] for c in checked) / max(1, len(checked))
    report["videos"].append({"id": name, "case": case, "checked_frames": len(checked), "good_share": round(share, 3)})
    if share < MIN_VIDEO_GOOD:
        print("video dropped after re-check", name, round(share, 3), flush=True)
        out.unlink(missing_ok=True)
        return None
    save_thumb(frames[len(frames) // 3], ROOT / "thumbs" / f"{name}_video.jpg")
    previews = []
    for k, i in enumerate(np.linspace(0, len(frames) - 1, PREVIEW_FRAMES).astype(int)):
        p = ROOT / "previews" / name / f"{k:02d}.jpg"
        save_thumb(frames[i], p)
        previews.append(f"previews/{name}/{k:02d}.jpg")
    item = {"id": name, "kind": "video", "case": case, "file": f"videos/{name}.mp4", "thumb": f"thumbs/{name}_video.jpg",
            "previews": previews, "duration": round(len(frames) / fps, 1), "title": title, "note": note_text,
            "credit": credit_info,
            "check": {"expected": case, "checked_frames": len(checked), "good_share": round(share, 3),
                      "mean_confidence": round(float(np.mean([c[1] for c in checked if c[0]] or [0])), 3)}}
    item.update(extra or {})
    return item


def build_videos(predict, metas, report):
    items, counts = [], {case: 0 for case in VIDEO_QUOTA}
    (ROOT / "videos").mkdir(exist_ok=True)
    for meta in metas:
        case = meta["case"]
        if meta["kind"] != "video" or case not in VIDEO_QUOTA or counts[case] >= VIDEO_QUOTA[case]:
            continue
        path = ROOT / meta["file"]
        fps, total, results = scan_video(case, predict, path)
        best = best_window(fps, results)
        print("video", case, meta["file"], "frames", total, "best", best and round(best[0], 3), flush=True)
        if best is None or best[0] < MIN_VIDEO_GOOD:
            report["videos"].append({"file": meta["file"], "case": case, "best_share": best and round(best[0], 3)})
            continue
        name = f"{case}_{counts[case] + 1:02d}"
        frames, out_fps = write_clip(path, ROOT / "videos" / f"{name}.mp4", best[1], best[2])
        title = species_title(case, meta)
        if case == "monkey":   # a real clip may show more than one monkey: do not call it "alone"
            title = tuple(t.replace(TITLES["monkey"][k], ("قرود · مقطع حقيقي", "Monkeys · real video")[k])
                          for k, t in enumerate(title))
        item = finish_video(name, case, frames, out_fps, predict, title, note(case),
                            credit(meta), report)
        if item:
            items.append(item)
            counts[case] += 1
    return items, counts


def animated_clip(image, seconds=10.0, fps=25, size=(1280, 720), zoom=0.22):
    """A slow pan-and-zoom over a still photo (used only when no real clip passed the check)."""
    h, w = image.shape[:2]
    frames = []
    total = int(seconds * fps)
    for i in range(total):
        t = i / (total - 1)
        z = 1.0 + zoom * (0.5 - 0.5 * np.cos(np.pi * t))
        cw, ch = w / z, h / z
        cx = w / 2 + (w - cw) / 2 * 0.6 * np.sin(np.pi * t)
        cy = h / 2
        x1, y1 = int(max(0, cx - cw / 2)), int(max(0, cy - ch / 2))
        crop = image[y1:y1 + int(ch), x1:x1 + int(cw)]
        frame, _ = engine.fit_still_image(crop, size)
        frames.append(frame)
    return frames, fps


def write_frames(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frames[0].shape[1::-1])
    for frame in frames:
        writer.write(frame)
    writer.release()


STORY = (("monkey", 13.0), ("empty", 7.0), ("monkey", 8.0))   # stays (ladder + water), leaves (> 5 s), returns


def story_clip(photos, predict, report):
    """A full story from two checked photos: monkeys arrive and stay, leave, then come back inside the window."""
    monkey = next((p for p in photos if p["case"] == "monkey_group"), None) or \
        next((p for p in photos if p["case"] == "monkey"), None)
    empty = next((p for p in photos if p["case"] == "empty"), None)
    if monkey is None or empty is None:
        return None
    images = {"monkey": cv2.imread(str(ROOT / monkey["file"])), "empty": cv2.imread(str(ROOT / empty["file"]))}
    frames, cases, fps = [], [], 25
    for case, seconds in STORY:
        part, fps = animated_clip(images[case], seconds, fps, zoom=0.08)
        frames += part
        cases += [case if case == "empty" else monkey["case"]] * len(part)
    name = "story_monkeys_leave_and_return"
    write_frames(ROOT / "videos" / f"{name}.mp4", frames, fps)
    step = max(1, int(round(fps / 6)))
    checked = [frame_ok(cases[i], predict, frames[i])[0] for i in range(0, len(frames), step)]
    share = sum(checked) / len(checked)
    report["videos"].append({"id": name, "case": "story", "checked_frames": len(checked), "good_share": round(share, 3)})
    if share < MIN_VIDEO_GOOD:
        (ROOT / "videos" / f"{name}.mp4").unlink(missing_ok=True)
        return None
    save_thumb(frames[len(frames) // 4], ROOT / "thumbs" / f"{name}.jpg")
    previews = []
    for k, i in enumerate(np.linspace(0, len(frames) - 1, PREVIEW_FRAMES).astype(int)):
        save_thumb(frames[i], ROOT / "previews" / name / f"{k:02d}.jpg")
        previews.append(f"previews/{name}/{k:02d}.jpg")
    return {"id": name, "kind": "video", "case": "monkey", "file": f"videos/{name}.mp4", "thumb": f"thumbs/{name}.jpg",
            "previews": previews, "duration": round(len(frames) / fps, 1),
            "title": ("القصة كاملة: القرود تجي، تروح، ترجع (صور متحركة)",
                      "Full story: monkeys arrive, leave, return (animated photos)"),
            "note": ("سلّم الردع ← رسالة الإبعاد ← عودة = كل الردع معاً (صور متحركة)",
                     "Ladder → driven away → return gets everything at once (animated photos)"),
            "credit": {"source": "Built from two library photos",
                       "page": f'{monkey["credit"].get("page")} + {empty["credit"].get("page")}',
                       "author": f'{monkey["credit"].get("author")} + {empty["credit"].get("author")}',
                       "license": f'{monkey["credit"].get("license")} + {empty["credit"].get("license")}',
                       "parts": [monkey["credit"], empty["credit"]]},
            "check": {"expected": "monkey / empty / monkey", "checked_frames": len(checked), "good_share": round(share, 3)},
            "animated_from": [monkey["file"], empty["file"]]}


def make_person_cutout(predict, metas, report):
    """The simulated person in demo scenes: the best standing person from the accepted person photos,
    cropped to the person (with a small margin). Saved with its credit; returns the library entry or None."""
    accepted = {r["file"] for r in report["photos"] if r.get("accepted_as") == "person"}
    best = None
    for meta in metas:
        if meta["file"] not in accepted:
            continue
        image = cv2.imread(str(ROOT / meta["file"]))
        if image is None:
            continue
        _, general = predict(image)
        people = [d for d in general if d[6] == "person"]
        if len(people) != 1:
            continue
        x1, y1, x2, y2, conf = people[0][:5]
        bw, bh = x2 - x1, y2 - y1
        if bh < 300 or bh / max(bw, 1) < 1.8:          # standing, full body, large enough to look sharp
            continue
        score = conf + min(bh / image.shape[0], 1.0)
        if best is None or score > best[0]:
            best = (score, meta, image, (x1, y1, x2, y2))
    if best is None:
        return None
    _, meta, image, (x1, y1, x2, y2) = best
    mx, my = 0.06 * (x2 - x1), 0.03 * (y2 - y1)
    h, w = image.shape[:2]
    crop = image[int(max(0, y1 - my)):int(min(h, y2 + my)), int(max(0, x1 - mx)):int(min(w, x2 + mx))]
    (ROOT / "assets").mkdir(exist_ok=True)
    cv2.imwrite(str(ROOT / "assets" / "person_cutout.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {"file": "assets/person_cutout.jpg", "credit": credit(meta)}


def main():
    metas = []
    for name in ("candidates.json", "candidates_videos.json"):
        if (CANDIDATES / name).is_file():
            metas += json.loads((CANDIDATES / name).read_text(encoding="utf8"))
    for meta in metas:
        meta["file"] = str(Path(meta["file"]).relative_to("candidates")) if meta["file"].startswith("candidates") else meta["file"]
        meta["file"] = "candidates/" + meta["file"].replace("\\", "/")
    for folder in ("images", "thumbs", "videos", "previews"):   # outputs of the previous build only
        shutil.rmtree(ROOT / folder, ignore_errors=True)
    predict, mode = engine.load_detector("stock_round2")
    report = {"model": mode, "thresholds": {"monkey": engine.CONF_BABOON, "bird": engine.CONF_BIRD,
                                            "others": engine.CONF_GENERAL},
              "rules": {"min_photo_conf": MIN_PHOTO_CONF, "min_video_good": MIN_VIDEO_GOOD},
              "photos": [], "videos": []}
    photos = build_photos(predict, metas, report)
    videos, counts = build_videos(predict, metas, report)
    # Fallback for a case with no real clip: animate checked photos of that case (labelled as such).
    (ROOT / "videos").mkdir(exist_ok=True)
    wanted = {"monkey": 2, "monkey_group": 1, "bird": 1, "person": 1, "sheep": 1, "cow": 1, "horse": 1, "dog": 1}
    for case, need in wanted.items():
        base_case = "monkey" if case.startswith("monkey") else case
        have = counts.get(base_case, 0) if case != "monkey_group" else 0
        sources = [p for p in photos if p["case"] == case]
        for n, source in enumerate(sources[:max(0, need - have)], 1):
            name = f"{case}_animated_{n}"
            frames, fps = animated_clip(cv2.imread(str(ROOT / source["file"])))
            write_frames(ROOT / "videos" / f"{name}.mp4", frames, fps)
            title = (source["title"][0] + " (صورة متحركة)", source["title"][1] + " (animated photo)")
            item = finish_video(name, case, frames, fps, predict, title, source["note"], source["credit"], report,
                                {"animated_from": source["file"]})
            if item:
                videos.append(item)
                counts[base_case] = counts.get(base_case, 0) + 1
    story = story_clip(photos, predict, report)
    if story:
        videos.insert(0, story)
    person_cutout = make_person_cutout(predict, metas, report)
    order = ["monkey", "monkey_group", "bird", "person", "sheep", "cow", "horse", "dog", "empty"]
    items = sorted(photos + videos, key=lambda i: (order.index(i["case"]), i["id"]))
    LIBRARY.write_text(json.dumps({"version": 1, "model": mode, "person_cutout": person_cutout, "items": items}, indent=1, ensure_ascii=False),
                       encoding="utf8")
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print("photos", len(photos), "videos", len(videos), flush=True)


if __name__ == "__main__":
    main()
