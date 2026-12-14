from pathlib import Path
import sys
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import smartfazzaa_deterrence as deterrence
import smartfazzaa_live as engine
from smartfazzaa_cameras import Camera
from smartfazzaa_ui import SourceError, open_camera, run_source


def blank():
    return np.zeros((300, 400, 3), dtype=np.uint8)


class DesktopSourceTests(TestCase):
    def test_diagnostic_window_always_loads_yoloe(self):
        capture = Mock()
        with (
            patch.object(sys, "argv", ["smartfazzaa_live.py", "--camera", "0"]),
            patch.object(engine, "load_detector", return_value=(Mock(), "YOLOE")) as load,
            patch.object(engine.cv2, "VideoCapture", return_value=capture),
            patch.object(engine.cv2, "destroyAllWindows"),
            patch.object(engine, "run_video"),
        ):
            engine.main()
        load.assert_called_once_with("yoloe")
        capture.release.assert_called_once()

    def test_camera_identity_survives_index_change(self):
        previous = Camera(0, "Camo", "unique-source", "msmf")
        current = Camera(3, "Camo", "unique-source", "msmf")
        with patch("smartfazzaa_ui.discover_cameras", return_value=[current]), patch("smartfazzaa_ui.cv2.VideoCapture") as cap:
            open_camera(previous)
        cap.assert_called_once_with(3, engine.cv2.CAP_MSMF)

    def test_missing_camera_does_not_fall_back_to_another_device(self):
        selected = Camera(0, "Camo", "camo", "msmf")
        other = Camera(0, "Webcam", "webcam", "msmf")
        with patch("smartfazzaa_ui.discover_cameras", return_value=[other]), patch("smartfazzaa_ui.cv2.VideoCapture") as cap:
            with self.assertRaisesRegex(SourceError, "camera_gone"):
                open_camera(selected)
        cap.assert_not_called()

    def test_still_photo_detects_without_tracking_or_opening_a_camera(self):
        det = (150, 75, 250, 225, 0.8, 0, "baboon")
        frames = []
        cached = {"baseline": (lambda _: ([det], []), "test")}
        with patch("smartfazzaa_ui.read_photo", return_value=blank()), patch("smartfazzaa_ui.cv2.VideoCapture") as cap:
            final = run_source(engine, "photos", Path("test.jpg"), "baseline", cached,
                               Event(), frames.append, Mock())
        cap.assert_not_called()
        self.assertIsNone(final)
        self.assertEqual(frames[0].status, "photo")
        self.assertEqual(frames[0].result.detections, (det,))
        self.assertFalse(frames[0].result.spraying)
        self.assertIsNone(frames[0].fps)

    def test_video_runs_tracking_loss_and_releases_capture(self):
        detections = (150, 75, 250, 225, 0.8, 0, "baboon")
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = 0
        cap.read.side_effect = [(True, blank()) for _ in range(11)] + [(False, None)]
        predict = Mock(side_effect=[([detections], [])] * 10 + [([], [])])
        frames = []
        # The earlier deterrent stages (ultrasonic, sound, light) are covered in test_deterrence.py;
        # here they take no time so this test still checks tracking, spray and target loss.
        with (
            patch("smartfazzaa_ui.cv2.VideoCapture", return_value=cap) as open_cap,
            patch.object(deterrence, "STAGE_SECONDS", 0.0),
        ):
            final = run_source(engine, "video", Path("test.avi"), "baseline",
                               {"baseline": (predict, "test")}, Event(), frames.append, Mock())
        open_cap.assert_called_once_with("test.avi")
        cap.release.assert_called_once()
        self.assertEqual(final, "finished")
        self.assertEqual(frames[-2].status, "spray")
        self.assertEqual(frames[-1].status, "lost")
        self.assertFalse(frames[-1].result.spraying)

    def test_video_read_failure_is_reported_and_released(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = False, None
        with patch("smartfazzaa_ui.cv2.VideoCapture", return_value=cap):
            with self.assertRaisesRegex(SourceError, "video_failed"):
                run_source(engine, "video", Path("broken.avi"), "baseline", {},
                           Event(), Mock(), Mock())
        cap.release.assert_called_once()
