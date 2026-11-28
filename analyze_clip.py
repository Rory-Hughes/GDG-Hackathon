"""Generate the dashboard replay from the calibrated parking clip."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "shared" / "static"
VEHICLES = {"small vehicle", "large vehicle"}
SAMPLES_PER_SECOND = 2


def analyze_clip():
    config = json.loads((ROOT / "data" / "stalls.json").read_text(encoding="utf-8"))
    stalls = {
        spot_id: np.array(points, dtype=np.int32)
        for spot_id, points in config["stalls"].items()
    }
    video = cv2.VideoCapture(str(STATIC / "lot.mp4"))
    samples = []
    displayed = set()
    previous = set()
    try:
        if not video.isOpened():
            raise ValueError("Could not open shared/static/lot.mp4")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < SAMPLES_PER_SECOND:
            raise ValueError("The clip must have a valid frame rate of at least 2 fps")

        model = YOLO("yolo11n-obb.pt")
        class_ids = [index for index, name in model.names.items() if name in VEHICLES]
        frame_index = 0
        while True:
            success, frame = video.read()
            if not success:
                break
            sample_index = len(samples)
            if frame_index == round(sample_index * fps / SAMPLES_PER_SECOND):
                if list(frame.shape[1::-1]) != config["frameSize"]:
                    raise ValueError("Clip dimensions do not match the stall calibration")
                prediction = model.predict(
                    frame, classes=class_ids, conf=0.25, device="cpu", verbose=False
                )[0]
                centers = prediction.obb.xywhr[:, :2].tolist()
                occupied = {
                    spot_id for spot_id, polygon in stalls.items()
                    if any(cv2.pointPolygonTest(polygon, center, False) > 0 for center in centers)
                }
                if sample_index == 0:
                    displayed = occupied.copy()
                else:
                    displayed.update(occupied & previous)
                    displayed.intersection_update(occupied | previous)
                previous = occupied
                samples.append({
                    "timeSec": sample_index / SAMPLES_PER_SECOND,
                    "occupiedIds": [spot_id for spot_id in stalls if spot_id in displayed],
                })
            frame_index += 1
    finally:
        video.release()

    if not samples:
        raise ValueError("The clip contains no readable frames")
    replay = {"spotIds": list(stalls), "samples": samples}
    output = STATIC / "replay.json"
    with NamedTemporaryFile(mode="w", dir=STATIC, suffix=".tmp", encoding="utf-8", delete=False) as file:
        temporary_output = Path(file.name)
    try:
        temporary_output.write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
        temporary_output.replace(output)
    finally:
        temporary_output.unlink(missing_ok=True)
    print(f"Saved {len(samples)} samples to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    analyze_clip()
