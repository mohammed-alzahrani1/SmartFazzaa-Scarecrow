"""Deterrence stages for SmartFazzaa (all simulated except a quiet test sound).

Ladder for a confirmed primate (baboon or monkey), one step after another while it stays:
    ultrasonic waves -> scare sound -> annoying light -> water spray -> report
Birds: sound + light only. People and farm animals (dog, horse, sheep, cow): no deterrent at all.

Only the sound is real, and it is deliberately quiet: it is a test sound, played from memory
with a low volume, and it can be muted. Ultrasonic waves, light, water and the report are
simulated on screen. The report is only a message; it is not sent anywhere.
"""

import atexit
import io
import tempfile
import wave
from pathlib import Path

import numpy as np

try:  # Windows only; elsewhere the sound is silently unavailable
    import winsound
except ImportError:  # pragma: no cover
    winsound = None

STAGE_SECONDS = 3.0          # time spent on each early stage while the primate stays
LOST_RESET_SECONDS = 5.0     # the ladder starts over after the primate is gone this long
REPORT_AFTER_SPRAYS = 2      # the simulated report appears after this many sprays
MAX_STEP_SECONDS = 1.0       # ignore long gaps between frames when counting time
FLASH_PER_SECOND = 1.5       # light pulses per second (kept below 3 Hz on purpose)
FLASH_STRENGTH = 0.22        # how bright the simulated flash is (0 none .. 1 white)
SOUND_VOLUME = 0.10          # quiet on purpose: this sound is for testing only

LADDER = ("ultrasonic", "sound", "light")
BIRD_ACTIONS = ("sound", "light")


class DeterrenceLadder:
    """Decides which deterrents are active from the time a confirmed primate has stayed."""

    def __init__(self):
        self.last_now = None
        self.reset()

    def reset(self):
        self.elapsed = 0.0
        self.absent_since = None
        self.sprays = 0
        self.reported = False
        self.actions = ()
        self.stage = None

    @property
    def water_allowed(self):
        return self.elapsed >= len(LADDER) * STAGE_SECONDS

    def update(self, now, target_present, birds_present, blocked):
        step = 0.0 if self.last_now is None else min(max(now - self.last_now, 0.0), MAX_STEP_SECONDS)
        self.last_now = now
        if blocked:
            # A person or a farm animal is in view: everything stops and the clock waits.
            self.actions, self.stage = (), None
            return
        if target_present:
            self.absent_since = None
            self.elapsed += step
            self.reported = self.reported or self.sprays >= REPORT_AFTER_SPRAYS
            if self.reported:
                self.stage, count = "report", len(LADDER)
            elif self.water_allowed:
                self.stage, count = "water", len(LADDER)
            else:
                count = min(len(LADDER), int(self.elapsed // STAGE_SECONDS) + 1)
                self.stage = LADDER[count - 1]
            self.actions = LADDER[:count] + (("report",) if self.reported else ())
            return
        if self.absent_since is None:
            self.absent_since = now
        elif now - self.absent_since >= LOST_RESET_SECONDS:
            self.reset()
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
            self._path = Path(tempfile.gettempdir()) / "smartfazzaa_test_tone.wav"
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
