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

    def test_overlapping_baboons_keep_the_closest_target_and_the_spray(self):
        self.start_spray()
        self.assertTrue(self.simulation.update([detection(312), detection(330)], [], 0.40))
        self.assertEqual(self.simulation.target, detection(312))     # the box closest to the old target
        self.assertEqual(len(self.simulation.turrets), 2)            # the other baboon gets its own sprayer

    def test_two_boxes_on_the_same_animal_use_one_sprayer(self):
        self.simulation.update([detection(320), detection(324)], [], 0)
        self.assertEqual(sum(t.target is not None for t in self.simulation.turrets), 1)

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

    def test_bird_threshold_is_lower_than_people_and_livestock(self):
        self.assertEqual(app.CONF_BIRD, 0.30)
        bird, weak_bird = detection(label="bird", score=0.33), detection(label="bird", score=0.25)
        weak = [detection(label=label, score=0.33) for label in ("person", *app.LIVESTOCK.values())]
        strong_dog = detection(label="dog", score=0.45)
        self.assertEqual(app.keep_general([bird, weak_bird, *weak, strong_dog]), [bird, strong_dog])

    def test_general_model_is_asked_for_low_confidence_birds(self):
        bird, dog = detection(label="bird", score=0.33), detection(label="dog", score=0.33)
        with (
            patch.object(app, "load_baboon_model", return_value=("custom", "TRAINED MODEL")),
            patch.object(app, "YOLO", return_value="general"),
            patch.object(app, "detect", side_effect=[[], [bird, dog]]) as detect,
        ):
            predict, _ = app.load_detector("baseline")
            self.assertEqual(predict(None), ([], [bird]))
        self.assertEqual(detect.call_args_list[1].args[2], app.CONF_BIRD)


def baboons(*xs):
    return [detection(x) for x in xs]


def run_group(sim, frames, primates, blockers=(), start=0):
    spraying = []
    for i in range(start, start + frames):
        spraying.append(sim.update(list(primates), list(blockers), i / 25))
    return spraying


class GroupTests(unittest.TestCase):
    """Baboons in view are one group: up to MAX_SPRAYERS sprayers share one ladder."""

    def setUp(self):
        self.sim = app.new_simulation(640, 480)

    def test_each_baboon_gets_its_own_sprayer_and_they_spray_together(self):
        run_group(self.sim, 260, baboons(100, 300, 500))
        self.assertEqual([t.confirmed for t in self.sim.turrets], [True, True, True])
        self.assertEqual(self.sim.sprays, 3)                       # one spray each
        self.assertEqual(self.sim.ladder.sprays, 1)                # but one round for the group

    def test_one_baboon_is_a_group_of_one(self):
        run_group(self.sim, 260, baboons(320))
        self.assertEqual(len(self.sim.turrets), 1)
        self.assertEqual(self.sim.sprays, 1)

    def test_a_new_baboon_joins_without_restarting_the_ladder_and_sprays_at_once(self):
        run_group(self.sim, 260, baboons(100, 300, 500))
        elapsed = self.sim.ladder.elapsed
        self.assertTrue(self.sim.ladder.water_allowed)
        before = self.sim.sprays
        spraying = run_group(self.sim, 40, baboons(100, 300, 500, 560 + 60), start=260)
        self.assertGreaterEqual(self.sim.ladder.elapsed, elapsed)  # the clock went on, no restart
        self.assertEqual(len(self.sim.turrets), 4)
        self.assertTrue(self.sim.turrets[3].confirmed or self.sim.sprays > before)
        self.assertTrue(any(spraying))

    def test_a_new_baboon_before_the_water_stage_just_joins_the_clock(self):
        run_group(self.sim, 100, baboons(100, 300))                # about 4 s, still a warning stage
        self.assertFalse(self.sim.ladder.water_allowed)
        spraying = run_group(self.sim, 60, baboons(100, 300, 500), start=100)
        self.assertFalse(any(spraying))                            # no water before the ladder allows it
        self.assertEqual(len(self.sim.turrets), 3)

    def test_a_fifth_baboon_gets_no_sprayer_but_the_group_goes_on(self):
        run_group(self.sim, 120, baboons(60, 200, 340, 480, 600))
        self.assertEqual(len(self.sim.turrets), app.MAX_SPRAYERS)
        self.assertTrue(self.sim.ladder.actions)

    def test_a_person_stops_every_sprayer(self):
        run_group(self.sim, 260, baboons(100, 300, 500))
        spraying = run_group(self.sim, 5, baboons(100, 300, 500), blockers=[detection(400, label="person")], start=260)
        self.assertFalse(any(spraying))
        self.assertTrue(all(t.target is None and t.confirm_count == 0 for t in self.sim.turrets))
        self.assertEqual(self.sim.ladder.actions, ())

    def test_when_one_baboon_leaves_the_others_go_on(self):
        run_group(self.sim, 120, baboons(100, 300, 500))
        run_group(self.sim, 30, baboons(100, 500), start=120)
        self.assertEqual(sum(t.confirmed for t in self.sim.turrets), 2)
        self.assertGreater(self.sim.ladder.elapsed, 4.0)           # the group clock was not reset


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
