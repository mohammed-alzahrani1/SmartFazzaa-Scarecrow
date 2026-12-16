"""Fetch candidate demo photos and videos from Wikimedia Commons (free licenses only).

Data only: files are saved as images/videos, never executed. Polite rate limit with retry on HTTP 429.
Output: demo_library/candidates/<case>/<file> plus candidates.json (title, page, author, license, url).
Run from the project root:  .\\.venv\\Scripts\\python.exe -B demo_library/tools/fetch_commons.py
"""
import html
import sys
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "candidates"
UA = {"User-Agent": "SmartFazzaaDemoFetch/1.0 (hackathon demo library; low-rate read-only use)"}
API = "https://commons.wikimedia.org/w/api.php?"
ALLOWED = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? [0-9.]+|cc by(-sa)?$)", re.I)

IMAGE_CASES = {
    "monkey": ["Papio hamadryas", "Quality images of Papio hamadryas", "Papio hamadryas in captivity",
               "Papio anubis", "Quality images of Papio anubis", "Papio anubis in zoos",
               "Chlorocebus pygerythrus", "Macaca mulatta"],
    "bird": ["Columba livia", "Passer domesticus", "Quality images of Columba livia", "Corvus splendens"],
    "sheep": ["Ovis aries", "Sheep in Saudi Arabia", "Quality images of sheep"],
    "cow": ["Bos taurus", "Cattle in Saudi Arabia", "Quality images of cattle"],
    "horse": ["Arabian horses", "Quality images of horses"],
    "dog": ["Saluki", "Quality images of dogs"],
    "person": ["Farmers", "Farmers in Saudi Arabia", "People walking"],
    "empty": ["Farmland in Saudi Arabia", "Agricultural fields", "Date palm plantations"],
}
VIDEO_CASES = {
    "monkey": ["Videos of Papio anubis", "Videos of Papio hamadryas", "Videos of Papio ursinus",
               "Videos of Papio cynocephalus", "Videos of Cercopithecidae", "Videos of Macaca fascicularis",
               "Videos of Macaca mulatta", "Videos of Macaca sylvanus", "Videos of Macaca fuscata",
               "Videos of Chlorocebus pygerythrus", "Videos of Chlorocebus", "Videos of primates"],
    "bird": ["Videos of Columba livia", "Videos of Columbidae", "Videos of Passer domesticus",
             "Videos of Corvus", "Videos of Acridotheres tristis", "Videos of birds"],
    "sheep": ["Videos of sheep"],
    "cow": ["Videos of grazing cattle", "Videos of cattle"],
    "horse": ["Videos of Arabian horses", "Videos of free roaming horses", "Videos of horses"],
    "dog": ["Videos of dogs"],
}
VIDEOS_ONLY = "videos" in sys.argv[1:]     # slow, polite pass for videos only
DOWNLOAD_PAUSE = 20 if VIDEOS_ONLY else 0


def get(url, binary=False, tries=6):
    wait = 5
    for _ in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
            time.sleep(6 if VIDEOS_ONLY else 1.5)
            return data if binary else json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(wait); wait = min(wait * 2, 120); continue
            raise
        except Exception:
            time.sleep(wait); wait = min(wait * 2, 120)
    raise RuntimeError("gave up: " + url)


def api(**p):
    p.update(format="json")
    d = get(API + urllib.parse.urlencode(p))
    if "error" in d:
        raise RuntimeError(d["error"].get("info"))
    return d


def files_in(cat, limit):
    d = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmlimit=500, cmtype="file")
    return [m["title"] for m in d.get("query", {}).get("categorymembers", [])][:limit]


def info(titles, width=None):
    out = []
    for i in range(0, len(titles), 20):
        p = dict(action="query", titles="|".join(titles[i:i + 20]), prop="imageinfo",
                 iiprop="url|size|mime|extmetadata")
        if width:
            p["iiurlwidth"] = width
        d = api(**p)
        for page in d.get("query", {}).get("pages", {}).values():
            if page.get("imageinfo"):
                out.append((page["title"], page["imageinfo"][0]))
    return out


def clean(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def main():
    OUT.mkdir(exist_ok=True)
    meta_path = OUT / ("candidates_videos.json" if VIDEOS_ONLY else "candidates.json")
    meta = json.loads(meta_path.read_text(encoding="utf8")) if meta_path.exists() else []
    have = {m["title"] for m in meta}
    passes = (("video", VIDEO_CASES, 8, None),) if VIDEOS_ONLY else \
        (("image", IMAGE_CASES, 25, 1280), ("video", VIDEO_CASES, 12, None))
    for kind, cases, per_cat, width in passes:
        for case, cats in cases.items():
            for cat in cats:
                try:
                    titles = [t for t in files_in(cat, 200) if t not in have]
                except Exception as e:
                    print("skip category", cat, e, flush=True); continue
                picked = 0
                for title, ii in info(titles[:80], width):
                    if picked >= per_cat:
                        break
                    mime = ii.get("mime", "")
                    if kind == "image" and mime not in ("image/jpeg", "image/png"):
                        continue
                    if kind == "video" and not mime.startswith(("video/", "application/ogg")):
                        continue
                    if kind == "video" and ii.get("size", 0) > 80e6:
                        continue
                    em = ii.get("extmetadata", {})
                    lic = clean(em.get("LicenseShortName", {}).get("value"))
                    if not ALLOWED.match(lic) or "nc" in lic.lower() or "nd" in lic.lower():
                        continue
                    url = ii.get("thumburl") if kind == "image" and ii.get("thumburl") else ii["url"]
                    ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".bin"
                    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", title[5:])[:90]
                    dest = OUT / kind / case / (Path(name).stem + ext)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        dest.write_bytes(get(url, binary=True))
                    except Exception as e:
                        print("download failed", title, e, flush=True); continue
                    meta.append({"kind": kind, "case": case, "category": cat, "title": title,
                                 "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                                 "page": ii.get("descriptionurl"), "url": url,
                                 "author": clean(em.get("Artist", {}).get("value"))[:200],
                                 "license": lic, "license_url": clean(em.get("LicenseUrl", {}).get("value")),
                                 "bytes": dest.stat().st_size})
                    have.add(title); picked += 1
                    time.sleep(DOWNLOAD_PAUSE)
                    meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf8")
                print(f"{kind} {case} <- {cat}: {picked}", flush=True)
    print("done", len(meta), flush=True)


if __name__ == "__main__":
    main()
