import unittest
from unittest.mock import Mock, patch

import numpy as np

import smartfazzaa_live as app


def detection(x=320, width=40, label="baboon", score=0.8):
    return (x - width / 2, 210, x + width / 2, 270, score, 0, label)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.simulation = app.SprayerSimulation(640, 480)
        self.target = detection()

    def start_spray(self):
        active = [self.simulation.update([self.target], [], frame / 25) for frame in range(10)]
        self.assertEqual(active, [False] * 9 + [True])

    def test_all_protected_classes_stop_spray_and_reset_confirmation(self):
        for label in ("person", *app.LIVESTOCK.values()):
            with self.subTest(label=label):
                self.setUp()
                self.start_spray()
                self.assertFalse(self.simulation.update([self.target], [detection(400, label=label)], 0.40))
                self.assertEqual(self.simulation.confirm_count, 0)
                self.assertGreater(self.simulation.aim[0], 320)

    def test_target_loss_stops_active_spray(self):
        self.start_spray()
        self.assertFalse(self.simulation.update([], [], 0.40))
        self.assertEqual(self.simulation.confirm_count, 0)
        self.assertIsNone(self.simulation.target)

    def test_target_switch_stops_active_spray(self):
        self.start_spray()
        self.assertFalse(self.simulation.update([detection(550)], [], 0.40))
        self.assertEqual(self.simulation.confirm_count, 1)

    def test_ambiguous_overlap_stops_active_spray(self):
        self.start_spray()
        self.assertFalse(self.simulation.update([detection(312), detection(330)], [], 0.40))
        self.assertIsNone(self.simulation.target)

    def test_keeps_same_target_when_a_larger_one_appears(self):
        self.start_spray()
        self.assertTrue(self.simulation.update([detection(324), detection(525, 60)], [], 0.40))
        self.assertEqual(self.simulation.target, detection(324))

    def test_different_detections_cannot_accumulate_confirmation(self):
        for index, x in enumerate((60, 560, 320)):
            self.simulation.update([detection(x)], [], index / 25)
        self.assertEqual(self.simulation.confirm_count, 1)

    def test_continuous_target_respects_cooldown(self):
        starts = []
        for frame in range(250):
            previous = self.simulation.sprays
            self.simulation.update([self.target], [], frame / 25)
            if self.simulation.sprays != previous:
                starts.append(frame)
        self.assertEqual(len(starts), 3)
        minimum_gap = app.SPRAY_SECONDS + app.COOLDOWN_SECONDS
        for first, second in zip(starts, starts[1:]):
            self.assertGreaterEqual((second - first) / 25, minimum_gap)

    def test_same_animal_with_two_prompt_labels_counts_once(self):
        best = detection(label="monkey", score=0.9)
        self.assertEqual(app.unique_primates([self.target, best]), [best])
        self.assertEqual(len(app.unique_primates([self.target, detection(450, label="monkey")])), 2)

    def test_custom_non_primate_detection_is_not_a_spray_target(self):
        with (
            patch.object(app, "load_baboon_model", return_value=("custom", "TRAINED MODEL")),
            patch.object(app, "YOLO", return_value="general"),
            patch.object(app, "detect", side_effect=[[self.target, detection(label="person")], []]),
        ):
            predict, _ = app.load_detector("baseline")
            self.assertEqual(predict(None), ([self.target], []))


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.cap = Mock()
        self.cap.read.side_effect = [(True, np.zeros((480, 640, 3), dtype=np.uint8)), (False, None)]
        self.cap.get.return_value = 25
        self.predict = Mock(return_value=([], []))

    def test_video_processes_first_frame_and_ends_normally(self):
        with patch.object(app.cv2, "imshow"), patch.object(app.cv2, "waitKey", return_value=-1):
            app.run_video(self.cap, "video.mp4", self.predict, "test")
        self.predict.assert_called_once()

    def test_birds_show_an_alert_with_no_spray(self):
        self.predict.return_value = ([], [detection(label="bird")])
        with (
            patch.object(app.cv2, "imshow"),
            patch.object(app.cv2, "waitKey", return_value=-1),
            patch.object(app, "draw_hud") as hud,
            patch.object(app, "draw_spray") as spray,
        ):
            app.run_video(self.cap, "video.mp4", self.predict, "test")
        self.assertEqual(hud.call_args.args[2], "RECOGNIZED: BIRD")
        spray.assert_not_called()

    def test_camera_disconnect_reports_the_selected_index(self):
        with patch.object(app.cv2, "imshow"), patch.object(app.cv2, "waitKey", return_value=-1):
            with self.assertRaisesRegex(SystemExit, "2"):
                app.run_video(self.cap, 2, self.predict, "test")

    def test_failed_screenshot_does_not_report_success(self):
        with (
            patch.object(app.cv2, "imshow"),
            patch.object(app.cv2, "waitKey", return_value=ord("s")),
            patch.object(app.cv2, "imwrite", return_value=False),
            patch("builtins.print") as report,
        ):
            app.run_video(self.cap, "video.mp4", self.predict, "test")
            self.assertIn("تعذر حفظ اللقطة", report.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
