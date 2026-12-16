import json
import tempfile
import unittest
from pathlib import Path

from smartfazzaa_library import LIBRARY_FILE, load_library

ALLOWED = ("CC0", "Public Domain", "Public domain", "PD", "CC BY ", "CC BY-SA", "CC BY 2", "CC BY 3", "CC BY 4")


class LibraryTests(unittest.TestCase):
    def test_missing_or_broken_file_gives_an_empty_library(self):
        self.assertEqual(load_library(Path(tempfile.gettempdir()) / "no_such_library.json"), [])
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / "library.json"
            broken.write_text("{not json", encoding="utf8")
            self.assertEqual(load_library(broken), [])

    def test_wrong_shapes_give_an_empty_library_or_are_skipped(self):
        # Codex C7: valid JSON with the wrong structure must not crash the gallery.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "library.json"
            (Path(folder) / "a.jpg").write_bytes(b"x")
            for data in ([], {"items": None}, {"items": [None, 3, "x", {"kind": "photo"},
                                                         {"kind": "photo", "file": "a.jpg", "title": "bad"}]}):
                path.write_text(json.dumps(data), encoding="utf8")
                self.assertEqual(load_library(path), [])

    def test_nested_wrong_types_are_skipped(self):
        # Codex C10: non-string preview paths or title/note texts must not crash the gallery.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "library.json"
            (Path(folder) / "a.mp4").write_bytes(b"x")
            ok = {"kind": "video", "file": "a.mp4", "title": ["أ", "A"], "note": ["", ""]}
            bad = [dict(ok, previews=[None]), dict(ok, previews=[3]), dict(ok, title=["أ", None]),
                   dict(ok, title=[1, 2]), dict(ok, note=["x", 5]), dict(ok, duration="long")]
            path.write_text(json.dumps({"items": bad}), encoding="utf8")
            self.assertEqual(load_library(path), [])
            path.write_text(json.dumps({"items": bad + [dict(ok, previews=[])]}), encoding="utf8")
            self.assertEqual(len(load_library(path)), 1)

    def test_items_without_their_file_are_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.jpg").write_bytes(b"x")
            ok = {"title": ["أ", "A"], "note": ["", ""]}
            data = {"items": [dict(ok, kind="photo", file="a.jpg"), dict(ok, kind="photo", file="gone.jpg"),
                              dict(ok, kind="other", file="a.jpg")]}
            (Path(folder) / "library.json").write_text(json.dumps(data), encoding="utf8")
            self.assertEqual([i["file"] for i in load_library(Path(folder) / "library.json")], ["a.jpg"])

    @unittest.skipUnless(LIBRARY_FILE.is_file(), "the demo library has not been built on this PC")
    def test_built_library_items_are_licensed_and_checked(self):
        items = load_library()
        if not items:
            self.skipTest("demo media not downloaded; build it with demo_library/tools")
        for item in items:
            with self.subTest(item=item["id"]):
                license_name = item["credit"]["license"] or ""
                self.assertTrue(license_name.startswith(ALLOWED), license_name)
                self.assertNotIn("NC", license_name)
                self.assertNotIn("ND", license_name)
                self.assertTrue(item["credit"].get("page") or item["credit"].get("source"))
                self.assertEqual(len(item["title"]), 2)
                if item["kind"] == "photo":
                    self.assertEqual(item["check"]["wrong_classes"], 0)
                else:
                    self.assertGreaterEqual(item["check"]["good_share"], 0.85)
                    self.assertTrue(item["preview_paths"])
                    self.assertTrue(all(p.is_file() for p in item["preview_paths"]))


if __name__ == "__main__":
    unittest.main()
