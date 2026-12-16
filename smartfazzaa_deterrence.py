"""Deterrence stages for SmartFazzaa (all simulated except a quiet test sound).

Ladder for a confirmed primate group (baboons or monkeys), one step after another while it stays:
    ultrasonic waves -> scare sound -> annoying light -> water spray -> alert
A group that was driven away and returns inside the return window gets every deterrent at once.
Birds: sound + light only. People and farm animals (dog, horse, sheep, cow): no deterrent at all.

Only the sound is real, and it is deliberately quiet: it is a test sound, played from memory
with a low volume, and it can be muted. Ultrasonic waves, light, water and the report are
simulated on screen. The report is only a message; it is not sent anywhere.
"""

import atexit
import io
import itertools
import os
import tempfile
import wave
from pathlib import Path

import numpy as np

try:  # Windows only; elsewhere the sound is silently unavailable
    import winsound
except ImportError:  # pragma: no cover
    winsound = None

STAGE_SECONDS = 3.0          # time spent on each early stage while the primate stays
DRIVEN_AWAY_SECONDS = 5.0    # no baboon for this long = the group is driven away (message + return window)
LOST_RESET_SECONDS = DRIVEN_AWAY_SECONDS   # kept for older code: same value as DRIVEN_AWAY_SECONDS
RETURN_MEMORY_SECONDS = 120.0   # return window, measured from the moment the group left. TEST value; real use: 600
ALERT_AFTER_ROUNDS_FIRST = 5    # first visit: the alert appears after this many spray rounds of the group
ALERT_AFTER_ROUNDS_RETURN = 2   # a returning group (fast round): the alert appears after this many rounds
MIN_VISIT_SECONDS = 1.0      # a confirmed group must have stayed this long to count as a visit (not a flicker)
MAX_STEP_SECONDS = 1.0       # ignore long gaps between frames when counting time
FLASH_PER_SECOND = 1.5       # light pulses per second (kept below 3 Hz on purpose)
FLASH_STRENGTH = 0.22        # how bright the simulated flash is (0 none .. 1 white)
SOUND_VOLUME = 0.10          # quiet on purpose: this sound is for testing only

LADDER = ("ultrasonic", "sound", "light")
BIRD_ACTIONS = ("sound", "light")


class DeterrenceLadder:
    """Decides which deterrents are active for the baboon group (one shared clock).

    Phases: "visit" (a group is here: the ladder, or the fast round for a returning group) and
    "away" (the group stayed at least MIN_VISIT_SECONDS and then was gone for DRIVEN_AWAY_SECONDS: a
    message and a countdown run; a return inside the window gets every deterrent at once, a return
    after it starts the ladder from the beginning).
    """

    def __init__(self):
        self.last_now = None
        self.reset()

    def reset(self):
        self.elapsed = 0.0
        self.absent_since = None
        self.sprays = 0              # spray ROUNDS of the group (the simulation adds to it)
        self.reported = False        # the simulated alert is showing
        self.actions = ()
        self.stage = None
        self.phase = "visit"
        self.fast = False            # True for a group that returned inside the window
        self.window_ends = None

    @property
    def water_allowed(self):
        return self.fast or self.elapsed >= len(LADDER) * STAGE_SECONDS

    @property
    def notice(self):
        """"driven_away" while the return window is open, otherwise an empty string."""
        return "driven_away" if self.phase == "away" else ""

    def window_left(self, now):
        return max(0.0, self.window_ends - now) if self.phase == "away" and self.window_ends is not None else 0.0

    def update(self, now, target_present, birds_present, blocked):
        step = 0.0 if self.last_now is None else min(max(now - self.last_now, 0.0), MAX_STEP_SECONDS)
        self.last_now = now
        if blocked:
            # A person or a farm animal is in view: everything stops and the clock waits.
            self.actions, self.stage = (), None
            return
        if target_present:
            if self.phase == "away":
                # The group came back inside the return window: every deterrent at once, no ladder.
                self.phase, self.fast, self.window_ends = "visit", True, None
                self.elapsed, self.sprays, self.reported = 0.0, 0, False
            self.absent_since = None
            self.elapsed += step
            limit = ALERT_AFTER_ROUNDS_RETURN if self.fast else ALERT_AFTER_ROUNDS_FIRST
            self.reported = self.reported or self.sprays >= limit
            if self.reported:
                self.stage, count = "report", len(LADDER)
            elif self.water_allowed:
                self.stage, count = "water", len(LADDER)
            else:
                count = min(len(LADDER), int(self.elapsed // STAGE_SECONDS) + 1)
                self.stage = LADDER[count - 1]
            self.actions = LADDER[:count] + (("report",) if self.reported else ())
            if birds_present:
                # Birds in view next to a confirmed primate: they get sound + light too (decision
                # 2026-12-15), merged without duplicates so the tone is never cut off or restarted.
                self.actions += tuple(a for a in BIRD_ACTIONS if a not in self.actions)
            return
        if self.absent_since is None:
            self.absent_since = now
        gone = now - self.absent_since
        if self.phase == "away":
            if gone >= RETURN_MEMORY_SECONDS:
                self.reset()                    # the window passed: the next visit starts the ladder over
        elif gone >= DRIVEN_AWAY_SECONDS:
            if self.elapsed >= MIN_VISIT_SECONDS:
                # The group stayed and then left (during the warnings or after the water): driven away.
                # Open the return window; a return inside it gets the fast round, never a fresh ladder.
                self.phase, self.window_ends = "away", self.absent_since + RETURN_MEMORY_SECONDS
            else:
                self.reset()                    # only a flicker (under MIN_VISIT_SECONDS): forget it
        self.actions, self.stage = (), None
        if birds_present:
            self.actions, self.stage = BIRD_ACTIONS, "birds"


def flash_on(now):
    """True during the bright half of each light pulse."""
    return int(now * FLASH_PER_SECOND * 2) % 2 == 0


def quiet_sound_wav(volume=SOUND_VOLUME, rate=22050):
    """One second of two alternating soft tones, built in memory (no file, no download)."""
    t = np.arange(rate) / rate
    tone = np.where((t * 4).astype(int) % 2 == 0, np.sin(2 * np.pi * 520 * t), np.sin(2 * np.pi * 760 * t))
    fade = np.minimum(1.0, np.minimum(t % 0.25, 0.25 - t % 0.25) / 0.02)   # no clicks at the edges
    samples = (tone * fade * volume * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return buffer.getvalue()


_PLAYER_COUNTER = itertools.count(1)


class SoundPlayer:
    """Plays the quiet test sound while the 'sound' deterrent is active. Can be muted."""

    def __init__(self):
        self.muted = False
        self.playing = False
        self.available = winsound is not None
        self._path = None
        if self.available:
            # Windows cannot loop a sound from memory asynchronously, so the tone is written once
            # to a small file in the system temp folder (outside the project) and removed on exit.
            # One file per player (process id + counter), so one player's cleanup never removes another's.
            name = f"smartfazzaa_test_tone_{os.getpid()}_{next(_PLAYER_COUNTER)}.wav"
            self._path = Path(tempfile.gettempdir()) / name
            self._path.write_bytes(quiet_sound_wav())
            atexit.register(self._remove_file)

    def _remove_file(self):
        self.stop()
        try:
            self._path.unlink()
        except (OSError, AttributeError):
            pass

    def sync(self, actions):
        if not self.available:
            return
        want = "sound" in actions and not self.muted
        if want and not self.playing:
            winsound.PlaySound(str(self._path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
            self.playing = True
        elif not want and self.playing:
            self.stop()

    def stop(self):
        if self.available and self.playing:
            winsound.PlaySound(None, winsound.SND_PURGE)
        self.playing = False

    def set_muted(self, muted):
        self.muted = bool(muted)
        if self.muted:
            self.stop()
