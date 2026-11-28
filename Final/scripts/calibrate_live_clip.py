"""Calibrate all parking columns in data/live_clip/lot.mp4 using YOLO11n-OBB + temporal cooldown."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLES_PER_SECOND = 2
VEHICLES = {"small vehicle", "large vehicle"}
COOLDOWN_OBSERVATIONS = 3  # Require 3 consecutive agreeing observations to flip state


def build_all_stalls() -> Dict[str, List[List[int]]]:
    """All 3 parking columns in the 384x304 calibrated lot.mp4 view."""
    stalls: Dict[str, List[List[int]]] = {}
    rows: List[Tuple[int, int]] = [
        (24, 56),
        (56, 87),
        (87, 118),
        (118, 150),
        (150, 182),
        (182, 214),
        (214, 245),
    ]
    for idx, (y1, y2) in enumerate(rows, start=1):
        stalls[f"L{idx}"] = [[0, y1], [62, y1], [62, y2], [0, y2]]
    for idx, (y1, y2) in enumerate(rows, start=1):
        stalls[f"B{idx}"] = [[137, y1], [213, y1], [213, y2], [137, y2]]
    for idx, (y1, y2) in enumerate(rows, start=1):
        stalls[f"A{idx}"] = [[213, y1], [289, y1], [289, y2], [213, y2]]
    return stalls


def main() -> None:
    live_dir = ROOT / "data" / "live_clip"
    vid_path = live_dir / "lot.mp4"
    stalls = build_all_stalls()
    stall_polys = {k: np.array(v, dtype=np.int32) for k, v in stalls.items()}

    (live_dir / "stalls.json").write_text(
        json.dumps({"frameSize": [384, 304], "stalls": stalls}, indent=2),
        encoding="utf-8",
    )

    model = YOLO("yolo11n-obb.pt")
    class_ids = [idx for idx, name in model.names.items() if name in VEHICLES]

    cap = cv2.VideoCapture(str(vid_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    samples = []
    history: Dict[str, Deque[bool]] = {
        sid: deque(maxlen=COOLDOWN_OBSERVATIONS) for sid in stalls
    }
    displayed: Dict[str, bool] = {}
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        sample_idx = len(samples)
        if frame_idx == round(sample_idx * fps / SAMPLES_PER_SECOND):
            pred = model.predict(
                frame, classes=class_ids, conf=0.22, imgsz=640, device="cpu", verbose=False
            )[0]
            centers = pred.obb.xywhr[:, :2].tolist() if pred.obb is not None else []
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            raw_occupied = set()
            for sid, poly in stall_polys.items():
                has_obb = any(
                    cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0
                    for cx, cy in centers
                )
                xs = [p[0] for p in stalls[sid]]
                ys = [p[1] for p in stalls[sid]]
                # Inner 70% crop avoids white lane lines on borders
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                mx = max(2, (x2 - x1) // 7)
                my = max(2, (y2 - y1) // 7)
                patch = gray[y1 + my : y2 - my, x1 + mx : x2 - mx]
                lap = float(np.abs(cv2.Laplacian(patch, cv2.CV_64F)).mean()) if patch.size else 0.0
                std = float(patch.std()) if patch.size else 0.0
                has_vehicle_texture = (std >= 34.0) and (lap >= 22.0)

                if has_obb or has_vehicle_texture:
                    raw_occupied.add(sid)

            # Temporal cooldown: require COOLDOWN_OBSERVATIONS consecutive agreeing frames to flip
            for sid in stalls:
                obs = sid in raw_occupied
                history[sid].append(obs)
                if sid not in displayed:
                    displayed[sid] = obs
                elif len(history[sid]) == COOLDOWN_OBSERVATIONS and all(
                    h == obs for h in history[sid]
                ):
                    displayed[sid] = obs

            samples.append(
                {
                    "timeSec": sample_idx / SAMPLES_PER_SECOND,
                    "occupiedIds": [sid for sid in stalls if displayed.get(sid, False)],
                }
            )
        frame_idx += 1

    cap.release()

    replay = {"spotIds": list(stalls.keys()), "samples": samples}
    (live_dir / "replay.json").write_text(json.dumps(replay, indent=2), encoding="utf-8")
    print(f"YOLO11n-OBB calibrated {len(stalls)} stalls; {len(samples)} samples with {COOLDOWN_OBSERVATIONS}-frame cooldown.")
    print("Sample 0 occupied:", len(samples[0]["occupiedIds"]), "/", len(stalls))
    # Print sample around t=15.0s (index 30) to verify against user screenshot
    if len(samples) > 30:
        occ30 = set(samples[30]["occupiedIds"])
        avail30 = [s for s in stalls if s not in occ30]
        print("At t=15.0s -> Occupied:", len(occ30), "Available:", avail30)


if __name__ == "__main__":
    main()
