import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

import smartfazzaa_deterrence as deterrence
import smartfazzaa_live as app

FPS = 25


def box(label="baboon", x=320, score=0.8):
    return (x - 20, 210, x + 20, 270, score, 0, label)


def run(simulation, frames, primates=True, blockers=(), birds=(), start=0):
    """Feed `frames` frames and return the list of (spraying, actions, stage) per frame."""
    out = []
    for i in range(start, start + frames):
        spraying = simulation.update([box()] if primates else [], list(blockers), i / FPS, list(birds))
        out.append((spraying, simulation.actions, simulation.stage))
    return out


class LadderTests(unittest.TestCase):
    def setUp(self):
        self.simulation = app.new_simulation(640, 480)
        self.seconds = deterrence.STAGE_SECONDS

    def frames(self, seconds):
        return int(seconds * FPS)

    def test_primate_goes_through_the_stages_in_order(self):
        seen = []
        for _, _, stage in run(self.simulation, self.frames(self.seconds * 3 + 6)):
            if stage and (not seen or seen[-1] != stage):
                seen.append(stage)
        self.assertEqual(seen[:4], ["ultrasonic", "sound", "light", "water"])

    def test_water_waits_for_the_three_earlier_stages(self):
        early = run(self.simulation, self.frames(self.seconds * 3 - 0.5))
        self.assertFalse(any(spraying for spraying, _, _ in early))
        later = run(self.simulation, self.frames(4), start=len(early))
        self.assertTrue(any(spraying for spraying, _, _ in later))

    def test_actions_add_up_stage_by_stage(self):
        frames = run(self.simulation, self.frames(self.seconds * 3 - 0.3))
        by_stage = {stage: actions for _, actions, stage in frames if stage}
        self.assertEqual(by_stage["ultrasonic"], ("ultrasonic",))
        self.assertEqual(by_stage["sound"], ("ultrasonic", "sound"))
        self.assertEqual(by_stage["light"], ("ultrasonic", "sound", "light"))

    def test_report_appears_after_two_sprays_and_water_is_listed_when_spraying(self):
        frames = run(self.simulation, self.frames(self.seconds * 3 + 25))
        self.assertTrue(any("report" in actions for _, actions, _ in frames))
        self.assertEqual(self.simulation.sprays >= deterrence.REPORT_AFTER_SPRAYS, True)

    def test_person_stops_every_deterrent_at_once(self):
        run(self.simulation, self.frames(self.seconds * 3 + 2))
        spraying, actions, stage = run(self.simulation, 1, blockers=[box("person", 400)], start=500)[0]
        self.assertFalse(spraying)
        self.assertEqual(actions, ())
        self.assertIsNone(stage)

    def test_farm_animals_get_no_deterrent(self):
        for label in app.LIVESTOCK.values():
            with self.subTest(label=label):
                sim = app.new_simulation(640, 480)
                frames = run(sim, self.frames(self.seconds * 3 + 3), blockers=[box(label, 400)])
                self.assertTrue(all(actions == () and not spraying for spraying, actions, _ in frames))

    def test_clock_waits_while_a_person_is_in_view_and_then_continues(self):
        run(self.simulation, self.frames(self.seconds + 0.5))              # now in the sound stage
        run(self.simulation, self.frames(10), blockers=[box("person", 400)], start=200)
        after = run(self.simulation, 6, start=500)                          # the target is confirmed again
        self.assertEqual(after[-1][2], "sound")                             # did not restart at ultrasonic

    def test_ladder_starts_over_after_the_primate_is_gone_for_a_while(self):
        run(self.simulation, self.frames(self.seconds * 2 + 1))
        run(self.simulation, self.frames(deterrence.LOST_RESET_SECONDS + 1), primates=False, start=400)
        self.assertEqual(self.simulation.ladder.elapsed, 0.0)

    def test_birds_get_sound_and_light_only(self):
        frames = run(self.simulation, self.frames(self.seconds * 3 + 3), primates=False, birds=[box("bird")])
        self.assertTrue(all(actions == deterrence.BIRD_ACTIONS and not spraying for spraying, actions, _ in frames))

    def test_a_primate_outranks_birds(self):
        frames = run(self.simulation, self.frames(1), birds=[box("bird")])
        self.assertEqual(frames[-1][1], ("ultrasonic",))

    def test_without_a_ladder_the_old_behaviour_is_unchanged(self):
        plain = app.SprayerSimulation(640, 480)
        active = [plain.update([box()], [], i / FPS) for i in range(10)]
        self.assertEqual(active, [False] * 9 + [True])
        self.assertEqual(plain.actions, ())


class StatusTests(unittest.TestCase):
    def analyze(self, primates=(), general=(), simulation=None, now=0.0):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return app.analyze_frame(frame, lambda _: (list(primates), list(general)), simulation, now)

    def test_safety_status_is_only_for_people(self):
        sim = app.new_simulation(640, 480)
        self.assertEqual(self.analyze(general=[box("person", 400)], simulation=sim).status, "safety")
        for label in app.LIVESTOCK.values():
            sim = app.new_simulation(640, 480)
            self.assertEqual(self.analyze(general=[box(label, 400)], simulation=sim).status, "animal", label)

    def test_a_person_wins_over_a_farm_animal_in_the_status(self):
        sim = app.new_simulation(640, 480)
        result = self.analyze(general=[box("dog", 300), box("person", 400)], simulation=sim)
        self.assertEqual(result.status, "safety")

    def test_stage_names_become_the_status(self):
        sim = app.new_simulation(640, 480)
        statuses = []
        for i in range(int(deterrence.STAGE_SECONDS * 3 * FPS)):
            statuses.append(self.analyze(primates=[box()], simulation=sim, now=i / FPS).status)
        for name in ("confirming", "ultrasonic", "sound", "light"):
            self.assertIn(name, statuses)

    def test_result_lists_water_when_spraying(self):
        sim = app.new_simulation(640, 480)
        results = [self.analyze(primates=[box()], simulation=sim, now=i / FPS)
                   for i in range(int((deterrence.STAGE_SECONDS * 3 + 3) * FPS))]
        self.assertTrue(any("water" in r.actions and r.spraying for r in results))

    def test_banner_and_flash_are_drawn_for_active_deterrents(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        app.draw_deterrents(frame, ("ultrasonic", "sound", "light", "report"), 0.0)
        self.assertGreater(int(frame.sum()), 0)
        quiet = np.zeros((240, 320, 3), dtype=np.uint8)
        app.draw_deterrents(quiet, (), 0.0)
        self.assertEqual(int(quiet.sum()), 0)

    def test_flash_stays_under_three_pulses_per_second(self):
        self.assertLess(deterrence.FLASH_PER_SECOND, 3)
        on = [deterrence.flash_on(i / 100) for i in range(100)]
        changes = sum(a != b for a, b in zip(on, on[1:]))
        self.assertLessEqual(changes, 6)


class SoundTests(unittest.TestCase):
    def test_test_sound_is_quiet_and_built_in_memory(self):
        data = deterrence.quiet_sound_wav()
        with wave.open(io.BytesIO(data)) as clip:
            samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
        self.assertLessEqual(abs(samples).max() / 32767, deterrence.SOUND_VOLUME + 0.01)
        self.assertGreater(abs(samples).max(), 0)

    def test_player_plays_only_while_sound_is_active_and_not_muted(self):
        with patch.object(deterrence, "winsound") as backend:
            player = deterrence.SoundPlayer()
            player.sync(("ultrasonic",))
            backend.PlaySound.assert_not_called()
            player.sync(("ultrasonic", "sound"))
            self.assertEqual(backend.PlaySound.call_count, 1)
            player.sync(("ultrasonic", "sound", "light"))
            self.assertEqual(backend.PlaySound.call_count, 1)            # already playing
            player.set_muted(True)                                        # mute silences it now
            self.assertFalse(player.playing)
            player.sync(("sound",))
            self.assertFalse(player.playing)
            player.set_muted(False)
            player.sync(("sound",))
            self.assertTrue(player.playing)
            player.sync(())
            self.assertFalse(player.playing)

    def test_sound_is_played_from_a_file_because_windows_cannot_loop_memory_async(self):
        # Regression: SND_MEMORY together with SND_ASYNC raises RuntimeError on Windows.
        fake = SimpleNamespace(SND_MEMORY=4, SND_ASYNC=1, SND_LOOP=8, SND_FILENAME=131072, SND_PURGE=64,
                               PlaySound=Mock())
        with patch.object(deterrence, "winsound", fake):
            player = deterrence.SoundPlayer()
            player.sync(("sound",))
        flags = fake.PlaySound.call_args.args[1]
        self.assertTrue(flags & fake.SND_FILENAME)
        self.assertFalse(flags & fake.SND_MEMORY)
        self.assertTrue(player._path.is_file())
        player._remove_file()

    def test_player_does_nothing_without_the_windows_sound_module(self):
        with patch.object(deterrence, "winsound", None):
            player = deterrence.SoundPlayer()
            player.sync(("sound",))
            player.stop()
            self.assertFalse(player.playing)

    def test_diagnostic_window_mutes_with_the_m_key(self):
        cap = Mock()
        cap.read.side_effect = [(True, np.zeros((480, 640, 3), dtype=np.uint8))] * 2 + [(False, None)]
        cap.get.return_value = 25
        sound = Mock(muted=False)
        keys = iter([ord("m"), -1])
        with (
            patch.object(app.cv2, "imshow"),
            patch.object(app.cv2, "waitKey", side_effect=lambda _: next(keys)),
            patch("builtins.print"),
        ):
            app.run_video(cap, "video.mp4", Mock(return_value=([], [])), "test", sound)
        sound.set_muted.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
