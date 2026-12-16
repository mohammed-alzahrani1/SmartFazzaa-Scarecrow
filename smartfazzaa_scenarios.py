"""Demo scenes for the photo library (display only).

A photo is analysed ONCE by the real detector. The scene then replays the real deterrence logic
(`analyze_frame`, `SprayerSimulation`, `DeterrenceLadder`) on that photo with a virtual clock, so the
viewer can watch every stage and skip to any of them. Nothing here changes the detection, the thresholds
or the deterrence rules: it only feeds the same functions with the cached detections, step by step.

Two things are simulated on purpose and labelled on screen:
  * "the monkeys leave": the cached primate boxes are hidden (the photo is dimmed),
  * "a person appears": one person box is added at the side of the photo.
"""

import cv2
import numpy as np

STEP = 1 / 15                  # virtual seconds per simulated frame (the lock counts frames, so keep it fixed)
SKIP_LIMIT_SECONDS = 240.0     # a skip never simulates more than this
STAY_BEFORE_LEAVING = 10.5     # for the "away" skip: the group stays this long (water has started) and then leaves
STAGES = ("ultrasonic", "sound", "light", "water", "report", "away", "returned")
LABEL_COLOR = (0, 215, 255)


class ScenarioPlayer:
    """Replays the deterrence logic on one analysed photo. `detections` = predict(frame) = (primates, general)."""

    def __init__(self, engine, frame, detections, person_image=None):
        self.engine = engine
        self.base = frame.copy()
        self.primates = [tuple(d) for d in detections[0]]
        self.general = [tuple(d) for d in detections[1]]
        h, w = self.base.shape[:2]
        # The simulated person stands at the side of the photo, away from the biggest primate.
        right = not self.primates or max(self.primates, key=engine.box_area)[0] < w / 2
        x1 = int(w * (0.80 if right else 0.04))
        box_w, box_h = int(w * 0.16), int(h * 0.74)
        self.person_image = None
        if person_image is not None and person_image.size:
            # A real person photo (a licensed library photo, cropped to the person) fitted into the slot,
            # so the simulated person looks like a person (owner request 2026-12-16).
            ph, pw = person_image.shape[:2]
            scale = min(w * 0.22 / pw, box_h / ph)
            box_w, box_h = max(1, int(pw * scale)), max(1, int(ph * scale))
            self.person_image = cv2.resize(person_image, (box_w, box_h), interpolation=cv2.INTER_AREA)
        x1 = int(w * 0.97) - box_w if right else int(w * 0.03)
        y1 = int(h * 0.96) - box_h
        self.person_box = (x1, y1, x1 + box_w, y1 + box_h, 0.99, 0, "person")
        self.reset()

    @property
    def has_primates(self):
        return bool(self.primates)

    @property
    def real_person(self):
        """A person found in the photo itself: the safety stop blocks every deterrent, so skips cannot work."""
        return any(d[6] == "person" for d in self.general)

    def skip_blocked(self):
        """Why the deterrence skips are unavailable now: "person_sim", "person_real", "no_primate" or None."""
        if not self.has_primates:
            return "no_primate"
        if self.real_person:
            return "person_real"
        if self.person:
            return "person_sim"
        return None

    def reset(self):
        h, w = self.base.shape[:2]
        self.simulation = self.engine.new_simulation(w, h)
        self.now = 0.0
        self.present = True        # the photo's primates are in view
        self.person = False        # the simulated person is in view
        self.result, self.image = None, None
        self.step(0.0)

    # ------------------------------------------------------------------ playback
    def _predict(self, _frame):
        if self.present:
            primates, general = list(self.primates), list(self.general)
        else:
            # The group left: remove the primates and any farm-animal box lying on a primate (a wrong label on
            # the same animal). People, birds and independent animals in the photo stay (Codex C5).
            on_primate = lambda d: any(self.engine.box_iou(d, p) >= 0.30 for p in self.primates)
            primates = []
            general = [d for d in self.general
                       if d[6] in ("person", "bird") or not (d[6] in self.engine.LIVESTOCK_LABELS and on_primate(d))]
        if self.person:
            general.append(self.person_box)
        return primates, general

    def _canvas(self):
        frame = self.base.copy()
        if not self.present and self.primates:
            frame = cv2.addWeighted(frame, 0.35, np.zeros_like(frame), 0.65, 0)
            for d in self.primates:
                x1, y1, x2, y2 = map(int, d[:4])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1, cv2.LINE_AA)
            self._tag(frame, "MONKEYS LEFT (simulated)", self.base.shape[0] - 150)
        if self.person:
            x1, y1, x2, y2 = map(int, self.person_box[:4])
            if self.person_image is not None:
                frame[y1:y2, x1:x2] = self.person_image
            else:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (60, 200, 60), -1)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            (tw, th), _ = cv2.getTextSize("SIMULATED", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y2 - th - 14), (x1 + tw + 12, y2), (0, 0, 0), -1)
            cv2.putText(frame, "SIMULATED", (x1 + 6, y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        LABEL_COLOR, 2, cv2.LINE_AA)
        return frame

    @staticmethod
    def _tag(frame, text, y):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = frame.shape[1] - tw - 18
        cv2.rectangle(frame, (x - 8, y - th - 8), (x + tw + 8, y + 8), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COLOR, 2, cv2.LINE_AA)

    def step(self, dt=STEP, draw=True):
        self.now += dt
        frame = self._canvas() if draw else self.base.copy()
        self.result = self.engine.analyze_frame(frame, self._predict, self.simulation, self.now)
        if draw:
            self._tag(frame, "DEMO SCENE (simulation)", self.base.shape[0] - 110)
            self.image = frame
        return self.result

    def advance(self, seconds):
        """Play `seconds` of virtual time (whole steps; the remainder is carried by the caller)."""
        steps = max(1, int(round(seconds / STEP)))
        for i in range(min(steps, 60)):
            self.step(STEP, draw=i == steps - 1)
        return self.result

    # ------------------------------------------------------------------ state
    @property
    def ladder(self):
        return self.simulation.ladder

    def stage(self):
        """The demo stage shown on the timeline, or None (confirming / no primate)."""
        if self.person:
            return "person"
        if self.ladder.notice:
            return "away"
        if not self.present:
            return None
        if self.ladder.reported:
            return "report"
        if self.result is not None and (self.result.spraying or "water" in self.result.actions):
            return "returned" if self.ladder.fast else "water"
        if self.ladder.fast and self.ladder.actions:
            return "returned"
        if self.ladder.water_allowed and self.ladder.actions:
            return "water"
        return self.ladder.stage if self.ladder.stage in ("ultrasonic", "sound", "light") else None

    # ------------------------------------------------------------------ skips (display only)
    def _run_until(self, done):
        limit = self.now + SKIP_LIMIT_SECONDS
        while not done() and self.now < limit:
            self.step(STEP, draw=False)
        self.step(STEP)          # draw the reached state
        return done()

    def skip_to(self, target):
        """Simulate from the start (same rules, virtual clock) until `target` is reached. True on success."""
        # A person (real or simulated) blocks every deterrent: refuse at once instead of simulating in vain
        # (Codex C1, C2). The simulated person is never removed silently.
        if target not in STAGES or self.skip_blocked():
            return False
        self.reset()
        ladder = self.ladder
        if target in ("ultrasonic", "sound", "light"):
            return self._run_until(lambda: ladder.stage == target)
        if target == "water":
            return self._run_until(lambda: self.result.spraying)
        if target == "report":
            return self._run_until(lambda: ladder.reported)
        # away / returned: the group stays until the water has started, then leaves.
        if not self._run_until(lambda: ladder.elapsed >= STAY_BEFORE_LEAVING):
            return False
        self.present = False
        if not self._run_until(lambda: ladder.notice == "driven_away"):
            return False
        if target == "away":
            return True
        self.advance(1.0)        # a short pause inside the return window, then the group comes back
        self.present = True
        return self._run_until(lambda: ladder.fast and bool(ladder.actions) and self.result.sprayers > 0)

    def set_person(self, on):
        self.person = bool(on)
        self.step(STEP)

    def set_present(self, on):
        self.present = bool(on)
        self.step(STEP)
