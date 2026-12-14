"""Measure YOLOE locally, with optional comparison to the archived baseline."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import ultralytics

from smartfazzaa_live import (
    CONFIRM_FRAMES,
    LIVESTOCK,
    PRIMATE_LABELS,
    SprayerSimulation,
    YOLOE_IMAGE_SIZE,
    box_center,
    fit_still_image,
    load_detector,
    unique_primates,
)


SIZE = (1280, 720)
ROOT = Path(__file__).resolve().parent
SAMPLES = (
    ("baboon", "olive-baboon-test.jpg", "primate"),
    ("dog", "dog-test.jpg", "dog"),
    ("sheep", "sheep-test.jpg", "sheep"),
    ("sparrow", "bird-test.jpg", "bird"),
    ("baboon-family", "baboon-family-test.jpg", "primate"),
)


def read_scaled(path, scale=1.0):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    frame, _ = fit_still_image(image, SIZE, scale)
    return frame


def test_scenes(sample_dir):
    assets = Path(ultralytics.__file__).parent / "assets"
    scenes = [(name, "person", read_scaled(assets / f"{name}.jpg")) for name in ("bus", "zidane")]
    for name, filename, expected in SAMPLES:
        path = sample_dir / filename
        if not path.is_file():
            print(f"Missing sample {path.name}, skipping.")
            continue
        scenes.append((name, expected, read_scaled(path)))
        if name == "baboon":
            for scale in (0.5, 0.25):
                scenes.append((f"{name}-{scale:g}x", expected, read_scaled(path, scale)))
    scenes.append(("empty", None, np.full((SIZE[1], SIZE[0], 3), 114, dtype=np.uint8)))
    return scenes


def measure_motion(predict, image_path):
    photo = cv2.imread(str(image_path))
    patch = cv2.resize(photo, (426, 284))
    simulation = SprayerSimulation(*SIZE)
    near_detection = confirmed = visible = gap_sprays = 0
    center_errors = []
    for i in range(40):
        x, y = 110 + i * 12, 220
        frame = np.full((SIZE[1], SIZE[0], 3), 114, dtype=np.uint8)
        is_visible = not 19 <= i < 23
        if is_visible:
            frame[y:y + 284, x:x + 426] = patch
        primates, general = predict(frame)
        primates = unique_primates(primates)
        blockers = [d for d in general if d[6] == "person" or d[6] in LIVESTOCK.values()]
        spraying = simulation.update(primates, blockers, i / 25)
        if not is_visible:
            gap_sprays += spraying
            continue
        visible += 1
        # The approximate reference center is marked on this specific public photo.
        center = np.array([x + 196, y + 175])
        near_detection += any(np.linalg.norm(box_center(det) - center) <= 80 for det in primates)
        if simulation.confirm_count >= CONFIRM_FRAMES and np.linalg.norm(box_center(simulation.target) - center) <= 80:
            confirmed += 1
            center_errors.append(np.linalg.norm(simulation.aim - center))
    error = f"{np.mean(center_errors):.1f} px" if center_errors else "n/a"
    print(
        f"translated photo: {near_detection}/{visible} visible frames detected near the mark, "
        f"{confirmed}/{visible} confirmed tracking frames, mean crosshair error {error} "
        f"on those frames, {gap_sprays}/4 missing frames spraying"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=ROOT / "weights")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--yoloe-imgsz", type=int, default=YOLOE_IMAGE_SIZE)
    parser.add_argument("--include-baseline", action="store_true", help="also test the old locally cached weights")
    args = parser.parse_args()
    if min(args.rounds, args.frames, args.yoloe_imgsz) < 1:
        parser.error("--rounds, --frames and --yoloe-imgsz must be positive")
    if args.include_baseline and not all(Path(name).is_file() for name in ("yolov8n.pt", "yolov8s-worldv2.pt")):
        parser.error("--include-baseline requires local yolov8n.pt and yolov8s-worldv2.pt")

    scenes = test_scenes(args.samples)
    print("CUDA:", torch.cuda.get_device_name() if torch.cuda.is_available() else "unavailable")
    print(f"YOLOE input size: {args.yoloe_imgsz}")
    predictors = {}
    if args.include_baseline:
        print("Archived baseline input size: 640")
        predictors["baseline"] = load_detector("baseline")[0]
    predictors["yoloe"] = load_detector("yoloe", yoloe_image_size=args.yoloe_imgsz)[0]
    timings = {name: [] for name in predictors}
    checks = {name: [0, 0] for name in predictors}
    for name, predict in predictors.items():
        for case, expected, image in scenes:
            primates, general = predict(image)
            found = unique_primates(primates) + general
            labels = {"primate" if d[6] in PRIMATE_LABELS else d[6] for d in found}
            wanted = {expected} if expected else set()
            checks[name][0] += bool(expected and expected in labels)
            checks[name][1] += bool(labels - wanted)
            boxes = " ".join(f"{d[6]}:{d[4]:.3f}" for d in found) or "-"
            print(f"{name:8} {case:14} expected={expected or '-':7} {boxes}")
        for index in range(12):
            predict(scenes[index % len(scenes)][2])

    for index in range(args.rounds):
        order = tuple(predictors)
        for name in order if index % 2 == 0 else order[::-1]:
            for frame_index in range(args.frames):
                image = scenes[frame_index % len(scenes)][2]
                started = perf_counter()
                predictors[name](image)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings[name].append((perf_counter() - started) * 1000)

    positive_scenes = sum(expected is not None for _, expected, _ in scenes)
    print("Scene presence checks only. The resized baboon scenes reuse a single photo.")
    for name, times in timings.items():
        hits, extras = checks[name]
        mean = np.mean(times)
        print(
            f"{name:8} {hits}/{positive_scenes} expected scene labels, "
            f"{extras}/{len(scenes)} scenes with an unexpected label, "
            f"{len(times)} frames, {1000 / mean:.2f} FPS, {mean:.2f} ms mean, "
            f"{np.percentile(times, 95):.2f} ms p95 (detection only)"
        )
        motion_photo = args.samples / "olive-baboon-test.jpg"
        if motion_photo.is_file():
            measure_motion(predictors[name], motion_photo)
            person_photo = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
            frame = read_scaled(motion_photo, 0.5)
            left = frame[:, 320:960].copy()
            right = read_scaled(person_photo, 0.5)[:, 320:960]
            mixed = np.hstack((left, right))
            primates, general = predictors[name](mixed)
            people = sum(d[6] == "person" for d in general)
            print(f"mixed baboon + people photo: {len(unique_primates(primates))} primate boxes, {people} person boxes")


if __name__ == "__main__":
    main()
