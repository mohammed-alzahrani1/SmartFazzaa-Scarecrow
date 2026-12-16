import unittest

import numpy as np

import smartfazzaa_deterrence as deterrence
import smartfazzaa_live as engine
from smartfazzaa_scenarios import STAGES, ScenarioPlayer

MONKEY = (500, 250, 700, 520, 0.80, 0, "monkey")
BIRD = (100, 100, 160, 150, 0.70, 14, "bird")
PERSON = (1000, 200, 1150, 700, 0.90, 0, "person")
SHEEP = (40, 500, 260, 700, 0.80, 18, "sheep")


def player(primates=(MONKEY,), general=()):
    return ScenarioPlayer(engine, np.full((720, 1280, 3), 114, np.uint8), (list(primates), list(general)))


class ScenarioTests(unittest.TestCase):
    def test_every_skip_reaches_its_stage(self):
        for target in STAGES:
            with self.subTest(target=target):
                scene = player()
                self.assertTrue(scene.skip_to(target))
                self.assertEqual(scene.stage(), target)
                self.assertIsNotNone(scene.image)

    def test_ladder_order_follows_the_real_timing(self):
        scene = player()
        seen = []
        for _ in range(int(40 / (1 / 15))):
            scene.step()
            stage = scene.stage()
            if stage and (not seen or seen[-1] != stage):
                seen.append(stage)
        self.assertEqual(seen[:5], ["ultrasonic", "sound", "light", "water", "report"])

    def test_skip_uses_the_real_stage_seconds(self):
        scene = player()
        scene.skip_to("water")
        self.assertGreaterEqual(scene.ladder.elapsed, len(deterrence.LADDER) * deterrence.STAGE_SECONDS)

    def test_report_text_appears_after_the_first_visit_rounds(self):
        scene = player()
        scene.skip_to("report")
        self.assertIn("report", scene.result.actions)
        self.assertGreaterEqual(scene.ladder.sprays, deterrence.ALERT_AFTER_ROUNDS_FIRST)

    def test_simulated_person_stops_everything(self):
        scene = player()
        scene.skip_to("water")
        scene.set_person(True)
        self.assertEqual(scene.result.status, "safety")
        self.assertFalse(scene.result.spraying)
        self.assertEqual(scene.result.actions, ())
        self.assertEqual(scene.stage(), "person")

    def test_away_opens_the_return_window_and_return_is_fast(self):
        scene = player()
        scene.skip_to("away")
        self.assertEqual(scene.result.notice, "driven_away")
        self.assertGreater(scene.result.window_left, 0)
        scene.skip_to("returned")
        self.assertTrue(scene.ladder.fast)
        self.assertEqual(set(deterrence.LADDER) - set(scene.result.actions), set())

    def test_photo_without_primates_has_no_skips(self):
        scene = player(primates=(), general=(BIRD,))
        self.assertFalse(scene.skip_to("water"))
        scene.advance(1.0)
        self.assertEqual(scene.result.status, "birds")
        self.assertEqual(set(scene.result.actions), set(deterrence.BIRD_ACTIONS))

    def test_scene_keeps_the_original_photo_untouched(self):
        scene = player()
        before = scene.base.copy()
        scene.skip_to("returned")
        self.assertTrue(np.array_equal(before, scene.base))

    def test_skip_keeps_the_simulated_person_and_is_refused(self):
        # Codex C1: a skip must never remove the simulated person silently.
        scene = player()
        scene.skip_to("water")
        scene.set_person(True)
        self.assertEqual(scene.skip_blocked(), "person_sim")
        self.assertFalse(scene.skip_to("report"))
        self.assertTrue(scene.person)
        self.assertEqual(scene.result.status, "safety")

    def test_photo_with_a_real_person_refuses_skips_at_once(self):
        # Codex C2: no long simulation when a person in the photo blocks every deterrent.
        scene = player(general=(PERSON,))
        start = scene.now
        self.assertEqual(scene.skip_blocked(), "person_real")
        self.assertFalse(scene.skip_to("water"))
        self.assertLess(scene.now - start, 1.0)

    def test_leaving_keeps_people_and_independent_animals(self):
        # Codex C5: only the primates (and labels lying on them) leave.
        on_monkey = (510, 260, 690, 510, 0.60, 16, "dog")
        scene = player(general=(PERSON, BIRD, on_monkey, SHEEP))
        scene.present = False
        primates, general = scene._predict(None)
        self.assertEqual(primates, [])
        self.assertEqual(sorted(d[6] for d in general), ["bird", "person", "sheep"])


if __name__ == "__main__":
    unittest.main()
