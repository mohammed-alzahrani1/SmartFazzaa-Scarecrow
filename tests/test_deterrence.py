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

    def test_replacement_primate_in_the_same_visit_goes_on_with_the_group_clock(self):
        # Owner decision 2026-12-15 (F5 absorbed by the group design): baboons that arrive while the
        # group is already at the water stage join it; they do not restart at the ultrasonic step.
        run(self.simulation, self.frames(self.seconds * 3 + 1))
        for i in range(3):
            self.simulation.update([box(x=540)], [], 10 + i / FPS)
        self.assertTrue(self.simulation.ladder.water_allowed)
        self.assertEqual(self.simulation.actions, ("ultrasonic", "sound", "light"))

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

    def test_alert_appears_only_after_five_spray_rounds_on_the_first_visit(self):
        seen_early, rounds_at_alert = False, None
        for i in range(self.frames(self.seconds * 3 + 40)):
            self.simulation.update([box()], [], i / FPS)
            ladder = self.simulation.ladder
            if ladder.reported and rounds_at_alert is None:
                rounds_at_alert = ladder.sprays
            seen_early = seen_early or (ladder.reported and ladder.sprays < deterrence.ALERT_AFTER_ROUNDS_FIRST)
        self.assertFalse(seen_early)
        self.assertEqual(rounds_at_alert, deterrence.ALERT_AFTER_ROUNDS_FIRST)
        self.assertIn("report", self.simulation.actions)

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

    def test_ladder_starts_over_after_the_return_window_has_passed(self):
        run(self.simulation, self.frames(self.seconds * 2 + 1))
        run(self.simulation, self.frames(deterrence.RETURN_MEMORY_SECONDS + 1), primates=False, start=400)
        self.assertEqual(self.simulation.ladder.elapsed, 0.0)
        self.assertEqual(self.simulation.notice, "")

    def test_a_short_flicker_is_forgotten_without_a_message(self):
        run(self.simulation, int(0.8 * FPS))                                # under MIN_VISIT_SECONDS
        run(self.simulation, self.frames(deterrence.DRIVEN_AWAY_SECONDS + 1), primates=False, start=300)
        self.assertEqual(self.simulation.notice, "")
        self.assertEqual(self.simulation.ladder.elapsed, 0.0)

    def test_birds_get_sound_and_light_only(self):
        frames = run(self.simulation, self.frames(self.seconds * 3 + 3), primates=False, birds=[box("bird")])
        self.assertTrue(all(actions == deterrence.BIRD_ACTIONS and not spraying for spraying, actions, _ in frames))

    def test_a_primate_keeps_its_ladder_and_birds_add_sound_and_light(self):
        frames = run(self.simulation, self.frames(1), birds=[box("bird")])
        self.assertEqual(frames[-1][2], "ultrasonic")                       # the primate ladder decides the stage
        self.assertEqual(frames[-1][1], ("ultrasonic", "sound", "light"))   # birds add sound + light at once

    def test_bird_sound_is_not_cut_when_the_primate_is_confirmed(self):
        frames = run(self.simulation, self.frames(self.seconds * 3 + 6), birds=[box("bird")])
        confirmed = [actions for _, actions, stage in frames if stage]
        self.assertTrue(all("sound" in actions and "light" in actions for actions in confirmed))
        self.assertIn(frames[-1][2], ("water", "report"))
        self.assertTrue(any(spraying for spraying, _, _ in frames))

    def test_bird_alone_before_the_primate_appears_keeps_sound_when_the_primate_arrives(self):
        before = run(self.simulation, self.frames(2), primates=False, birds=[box("bird")])
        after = run(self.simulation, self.frames(4), birds=[box("bird")], start=50)
        self.assertEqual(before[-1][1], deterrence.BIRD_ACTIONS)
        self.assertTrue(all("sound" in actions for _, actions, _ in after))

    def test_person_stops_the_primate_ladder_and_the_bird_deterrents(self):
        run(self.simulation, self.frames(5), birds=[box("bird")])
        frames = run(self.simulation, self.frames(1), blockers=[box("person", x=500)], birds=[box("bird")], start=125)
        self.assertTrue(all(actions == () and not spraying for spraying, actions, _ in frames))

    def test_farm_animal_stops_the_primate_ladder_and_the_bird_deterrents(self):
        for label in ("dog", "horse", "sheep", "cow"):
            with self.subTest(label=label):
                self.setUp()
                run(self.simulation, self.frames(5), birds=[box("bird")])
                frames = run(self.simulation, self.frames(1), blockers=[box(label, x=500)], birds=[box("bird")], start=125)
                self.assertTrue(all(actions == () for _, actions, _ in frames))

    def test_without_a_ladder_the_old_behaviour_is_unchanged(self):
        plain = app.SprayerSimulation(640, 480)
        active = [plain.update([box()], [], i / FPS) for i in range(10)]
        self.assertEqual(active, [False] * 9 + [True])
        self.assertEqual(plain.actions, ())


class ReturnWindowTests(unittest.TestCase):
    """Driven away -> return window with a countdown -> fast round (or a fresh ladder after the window)."""

    def setUp(self):
        self.sim = app.new_simulation(640, 480)
        self.ladder = self.sim.ladder
        self.clock = 0

    def stay(self, seconds, primates=True, **kw):
        frames = run(self.sim, int(seconds * FPS), primates=primates, start=self.clock, **kw)
        self.clock += len(frames)
        return frames

    def reach_water_and_leave(self, away_seconds):
        self.stay(deterrence.STAGE_SECONDS * 3 + 3)
        self.assertTrue(self.ladder.water_allowed)
        self.stay(away_seconds, primates=False)

    def test_leaving_after_water_shows_the_message_and_a_countdown(self):
        self.reach_water_and_leave(deterrence.DRIVEN_AWAY_SECONDS + 10)
        now = (self.clock - 1) / FPS
        self.assertEqual(self.sim.notice, "driven_away")
        expected = deterrence.RETURN_MEMORY_SECONDS - (deterrence.DRIVEN_AWAY_SECONDS + 10)
        self.assertAlmostEqual(self.ladder.window_left(now), expected, delta=0.2)
        self.assertEqual(self.sim.actions, ())

    def test_the_countdown_goes_down_and_the_window_closes(self):
        self.reach_water_and_leave(deterrence.DRIVEN_AWAY_SECONDS + 1)
        first = self.ladder.window_left((self.clock - 1) / FPS)
        self.stay(20, primates=False)
        self.assertLess(self.ladder.window_left((self.clock - 1) / FPS), first - 19)
        self.stay(deterrence.RETURN_MEMORY_SECONDS, primates=False)
        self.assertEqual(self.sim.notice, "")

    def test_a_return_inside_the_window_gets_every_deterrent_and_water_at_once(self):
        self.reach_water_and_leave(30)
        frames = self.stay(2)
        self.assertTrue(self.ladder.fast)
        self.assertEqual(self.sim.actions, ("ultrasonic", "sound", "light"))   # no ladder, all together
        self.assertTrue(self.ladder.water_allowed)
        self.assertTrue(any(spraying for spraying, _, _ in frames))            # water within about 1 second
        self.assertEqual(self.sim.notice, "")

    def test_baboons_that_left_during_the_warnings_also_get_the_window_and_the_fast_round(self):
        self.stay(deterrence.STAGE_SECONDS * 2)                  # left in the sound stage, before any water
        self.assertFalse(self.ladder.water_allowed)
        self.stay(deterrence.DRIVEN_AWAY_SECONDS + 1, primates=False)
        self.assertEqual(self.sim.notice, "driven_away")
        frames = self.stay(2)
        self.assertTrue(self.ladder.fast)                         # not reset: water at once
        self.assertTrue(any(spraying for spraying, _, _ in frames))

    def test_a_return_after_the_window_starts_the_ladder_from_the_beginning(self):
        self.reach_water_and_leave(deterrence.RETURN_MEMORY_SECONDS + 5)
        self.stay(1)
        self.assertFalse(self.ladder.fast)
        self.assertEqual(self.sim.stage, "ultrasonic")
        self.assertFalse(self.ladder.water_allowed)

    def test_the_alert_after_a_return_comes_after_two_rounds_not_five(self):
        self.reach_water_and_leave(30)
        rounds_at_alert = None
        for _ in range(self.frames_for(25)):
            self.stay(1 / FPS)
            if self.ladder.reported and rounds_at_alert is None:
                rounds_at_alert = self.ladder.sprays
        self.assertEqual(rounds_at_alert, deterrence.ALERT_AFTER_ROUNDS_RETURN)

    def frames_for(self, seconds):
        return int(seconds * FPS)

    def test_the_return_round_starts_its_own_round_count_and_clears_the_old_alert(self):
        self.stay(40)                                    # first visit long enough to raise the alert
        self.assertTrue(self.ladder.reported)
        self.stay(deterrence.DRIVEN_AWAY_SECONDS + 5, primates=False)
        self.stay(0.3)
        self.assertFalse(self.ladder.reported)
        self.assertLessEqual(self.ladder.sprays, 1)

    def test_after_a_return_round_and_leaving_again_a_new_window_opens(self):
        self.reach_water_and_leave(20)
        self.stay(6)
        self.stay(deterrence.DRIVEN_AWAY_SECONDS + 1, primates=False)
        self.assertEqual(self.sim.notice, "driven_away")

    def test_a_person_in_view_stops_the_fast_round_too(self):
        self.reach_water_and_leave(20)
        self.stay(1)
        frames = self.stay(1, blockers=[box("person", 400)])
        self.assertTrue(all(actions == () and not spraying for spraying, actions, _ in frames))


class WrongLabelTests(unittest.TestCase):
    """Owner decision (F6): a farm-animal label next to or on a baboon never stops the baboon's deterrents."""

    def analyze(self, primates=(), general=(), simulation=None, now=0.0):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        return app.analyze_frame(frame, lambda _: (list(primates), list(general)), simulation, now)

    def play(self, general, seconds=14, primates=(box(),)):
        sim = app.new_simulation(640, 480)
        results = [self.analyze(primates=list(primates), general=list(general), simulation=sim, now=i / FPS)
                   for i in range(int(seconds * FPS))]
        return sim, results

    def test_every_farm_animal_label_next_to_a_baboon_keeps_the_full_deterrence(self):
        for label in app.LIVESTOCK.values():
            with self.subTest(label=label):
                sim, results = self.play([box(label, 500)])
                self.assertTrue(any(r.spraying for r in results))
                self.assertIn("sound", results[-1].actions)
                self.assertNotEqual(results[-1].status, "animal")

    def test_a_wrong_farm_animal_label_on_the_baboon_itself_does_not_stop_it(self):
        sim, results = self.play([box("sheep", 322, 0.7)])
        self.assertTrue(any(r.spraying for r in results))

    def test_farm_animals_alone_still_get_no_deterrent(self):
        for label in app.LIVESTOCK.values():
            with self.subTest(label=label):
                sim, results = self.play([box(label, 400)], primates=())
                self.assertTrue(all(not r.spraying and r.actions == () and r.status == "animal" for r in results))

    def test_a_person_still_stops_a_baboon_deterrence_for_now(self):
        sim, results = self.play([box("person", 500)])
        self.assertTrue(all(not r.spraying and r.actions == () and r.status == "safety" for r in results))

    def test_a_sheep_appearing_after_the_ladder_started_does_not_pause_it(self):
        sim = app.new_simulation(640, 480)
        for i in range(int(6 * FPS)):
            self.analyze(primates=[box()], simulation=sim, now=i / FPS)
        before = sim.ladder.elapsed
        for i in range(int(2 * FPS)):
            self.analyze(primates=[box()], general=[box("sheep", 500)], simulation=sim, now=6 + i / FPS)
        self.assertGreater(sim.ladder.elapsed, before + 1.5)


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

    def test_away_and_returned_statuses_and_the_countdown_text(self):
        sim = app.new_simulation(640, 480)
        for i in range(int(12 * FPS)):
            self.analyze(primates=[box()], simulation=sim, now=i / FPS)
        gone = [self.analyze(simulation=sim, now=12 + i / FPS) for i in range(int(8 * FPS))]
        self.assertEqual(gone[-1].status, "away")
        self.assertEqual(gone[-1].notice, "driven_away")
        self.assertAlmostEqual(gone[-1].window_left, deterrence.RETURN_MEMORY_SECONDS - 7.96, delta=0.3)
        back = [self.analyze(primates=[box()], simulation=sim, now=20 + i / FPS) for i in range(int(1 * FPS))]
        self.assertIn("returned", [r.status for r in back])
        self.assertEqual(app.countdown_text(95), "1:35")
        self.assertEqual(app.countdown_text(0.2), "0:01")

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
    def test_one_player_cleanup_keeps_the_other_players_file(self):
        first, second = deterrence.SoundPlayer(), deterrence.SoundPlayer()
        try:
            self.assertTrue(first._path.exists() and second._path.exists())
            first._remove_file()
            self.assertFalse(first._path.exists())
            self.assertTrue(second._path.exists())
        finally:
            second._remove_file()
            first._remove_file()
        self.assertFalse(second._path.exists())

    def test_sound_instances_have_independent_temporary_files(self):
        with (
            patch.object(deterrence, "winsound"),
            patch.object(deterrence.Path, "write_bytes"),
            patch.object(deterrence.atexit, "register"),
        ):
            first = deterrence.SoundPlayer()
            second = deterrence.SoundPlayer()
        self.assertNotEqual(first._path, second._path)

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
