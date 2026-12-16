"""Fetch candidate demo photos from Openverse (Flickr photos under licenses that allow reuse and changes).

Only CC0, Public Domain Mark, CC BY and CC BY-SA are kept (no NC, no ND). Files are data only.
Adds to demo_library/candidates/candidates.json, same fields as fetch_commons.py (plus "source").
Run from the project root:  .\\.venv\\Scripts\\python.exe -B demo_library/tools/fetch_openverse.py
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "candidates"
UA = {"User-Agent": "SmartFazzaaDemoFetch/1.0 (hackathon demo library; low-rate read-only use)"}
API = "https://api.openverse.org/v1/images/?"
ALLOWED = {"by", "by-sa", "cc0", "pdm"}
QUERIES = {
    "monkey": ["hamadryas baboon", "baboon", "baboon troop", "baboons group", "macaque monkey", "vervet monkey"],
    "bird": ["pigeon", "sparrow", "crow bird", "dove bird"],
    "sheep": ["sheep", "sheep flock"],
    "cow": ["cow", "cattle grazing"],
    "horse": ["arabian horse", "horse field"],
    "dog": ["dog", "saluki dog"],
    "person": ["farmer field", "man walking"],
    "empty": ["farm field", "date palm farm", "vegetable garden"],
}
PER_QUERY = 18


def get(url, binary=False):
    wait = 5
    for _ in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            return data if binary else json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(wait); wait *= 2; continue
            raise
        except Exception:
            time.sleep(wait); wait *= 2
    raise RuntimeError("gave up: " + url)


def main():
    OUT.mkdir(exist_ok=True)
    meta_path = OUT / "candidates.json"
    meta = json.loads(meta_path.read_text(encoding="utf8")) if meta_path.exists() else []
    have = {m.get("page") for m in meta}
    for case, queries in QUERIES.items():
        for query in queries:
            picked = 0
            for page in (1, 2):
                if picked >= PER_QUERY:
                    break
                params = dict(q=query, license_type="commercial,modification", source="flickr",
                              page_size=20, page=page, mature="false")
                try:
                    results = get(API + urllib.parse.urlencode(params)).get("results", [])
                except Exception as e:
                    print("search failed", query, e, flush=True); break
                time.sleep(4)
                for r in results:
                    if picked >= PER_QUERY:
                        break
                    if r.get("license") not in ALLOWED or r.get("foreign_landing_url") in have:
                        continue
                    if (r.get("width") or 0) and r["width"] < 500:
                        continue
                    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", (r.get("title") or "image"))[:60] + "_" + r["id"][:8]
                    dest = OUT / "image" / case / (name + ".jpg")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        dest.write_bytes(get(r["url"], binary=True))
                    except Exception as e:
                        print("download failed", r["url"], e, flush=True); continue
                    lic = "CC0" if r["license"] == "cc0" else "Public Domain Mark" if r["license"] == "pdm" else \
                        f'CC {r["license"].upper()} {r.get("license_version") or ""}'.strip()
                    meta.append({"kind": "image", "case": case, "category": query, "title": r.get("title") or "",
                                 "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                                 "page": r.get("foreign_landing_url"), "url": r["url"],
                                 "author": (r.get("creator") or "")[:200], "license": lic,
                                 "license_url": r.get("license_url"), "source": "Flickr via Openverse",
                                 "bytes": dest.stat().st_size})
                    have.add(r.get("foreign_landing_url"))
                    picked += 1
                    meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf8")
            print(f"{case} <- {query}: {picked}", flush=True)
    print("done", len(meta), flush=True)


if __name__ == "__main__":
    main()
