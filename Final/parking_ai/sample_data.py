"""Local synthetic parking lot generator for offline testing and demos."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from parking_ai.zones import ParkingZone, default_demo_zones, save_zones


def _draw_car(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    body_color: Tuple[int, int, int],
    plate_text: str = "ABC-123",
) -> None:
    """Draw a top-down stylized vehicle with windshield and plate."""
    cv2.rectangle(img, (x1 + 3, y1 + 3), (x2 + 3, y2 + 3), (25, 25, 25), -1)  # shadow
    cv2.rectangle(img, (x1, y1), (x2, y2), body_color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)

    w, h = x2 - x1, y2 - y1
    if h >= w:  # vertical car
        cv2.rectangle(img, (x1 + 8, y1 + int(h * 0.18)), (x2 - 8, y1 + int(h * 0.38)), (45, 60, 75), -1)
        cv2.rectangle(img, (x1 + 8, y1 + int(h * 0.65)), (x2 - 8, y1 + int(h * 0.82)), (45, 60, 75), -1)
        cv2.rectangle(img, (x1 + 16, y2 - 12), (x2 - 16, y2 - 3), (240, 240, 240), -1)
    else:  # horizontal car
        cv2.rectangle(img, (x1 + int(w * 0.18), y1 + 8), (x1 + int(w * 0.36), y2 - 8), (45, 60, 75), -1)
        cv2.rectangle(img, (x1 + int(w * 0.64), y1 + 8), (x1 + int(w * 0.82), y2 - 8), (45, 60, 75), -1)
        cv2.rectangle(img, (x2 - 12, y1 + 14), (x2 - 3, y2 - 14), (240, 240, 240), -1)

    cv2.putText(
        img,
        plate_text,
        (x1 + 6, y1 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _base_lot_canvas(zones: List[ParkingZone], width: int = 960, height: int = 540) -> np.ndarray:
    img = np.full((height, width, 3), (58, 62, 68), dtype=np.uint8)
    # Subtle asphalt texture
    rng = np.random.default_rng(42)
    noise = rng.integers(-6, 7, size=(height, width, 1), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Driving lane markings
    for x in range(40, 760, 55):
        cv2.rectangle(img, (x, 266), (x + 28, 274), (215, 215, 215), -1)

    for z in zones:
        pts = z.to_numpy()
        if z.zone_type == "slot":
            cv2.polylines(img, [pts], True, (230, 230, 230), 2)
        elif z.zone_type == "handicapped":
            cv2.polylines(img, [pts], True, (255, 180, 40), 2)
            cx, cy = z.center
            cv2.putText(img, "ADA", (cx - 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 60), 2)
        elif z.zone_type == "no_parking":
            cv2.polylines(img, [pts], True, (0, 200, 255), 2)
            x1, y1, x2, y2 = z.bbox
            for offset in range(-80, 140, 22):
                cv2.line(img, (max(x1, x1 + offset), y1), (min(x2, x1 + offset + 60), y2), (0, 175, 230), 1)
            cv2.putText(img, "NO PARK", (x1 + 12, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 255), 2)
        elif z.zone_type == "fire_lane":
            cv2.polylines(img, [pts], True, (40, 40, 230), 3)
            x1, y1, x2, y2 = z.bbox
            cv2.putText(img, "FIRE LANE", (x1 + 8, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 60, 255), 2)

    return img


def generate_sample_image(out_path: str | Path) -> Tuple[Path, List[Tuple[int, int, int, int]]]:
    """Generate a single sample parking lot image and return (path, vehicle_boxes)."""
    zones = default_demo_zones()
    img = _base_lot_canvas(zones)

    # Cars parked legitimately in A1, A3, A5, B2, H1
    cars = [
        (92, 68, 163, 175, (180, 75, 55), "GSD-101"),     # A1
        (322, 68, 393, 175, (65, 130, 185), "KLM-204"),   # A3
        (552, 68, 623, 175, (85, 155, 95), "XYZ-889"),    # A5
        (207, 368, 278, 475, (170, 170, 175), "TRK-402"), # B2
        (552, 368, 623, 475, (70, 100, 175), "ADA-009"),  # H1
        # Illegally parked: straddling B3 & B4
        (382, 368, 468, 475, (50, 70, 210), "DBL-911"),
        # Illegally parked: in Fire Lane FL1
        (815, 200, 890, 315, (45, 45, 195), "FIR-666"),
    ]
    for x1, y1, x2, y2, color, plate in cars:
        _draw_car(img, x1, y1, x2, y2, color, plate)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return out_path, [(c[0], c[1], c[2], c[3]) for c in cars]


def generate_sample_video(out_path: str | Path, num_frames: int = 90, fps: int = 15) -> Path:
    """Generate a 6-second synthetic parking lot video with passing traffic + violations."""
    zones = default_demo_zones()
    base = _base_lot_canvas(zones)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (960, 540),
    )

    static_cars = [
        (92, 68, 163, 175, (180, 75, 55), "GSD-101"),     # A1
        (322, 68, 393, 175, (65, 130, 185), "KLM-204"),   # A3
        (552, 68, 623, 175, (85, 155, 95), "XYZ-889"),    # A5
        (207, 368, 278, 475, (170, 170, 175), "TRK-402"), # B2
        # Straddling B3/B4 for the whole clip (triggers violation)
        (382, 368, 468, 475, (50, 70, 210), "DBL-911"),
        # Parked in Fire Lane for the whole clip (triggers violation)
        (815, 200, 890, 315, (45, 45, 195), "FIR-666"),
    ]

    for idx in range(num_frames):
        frame = base.copy()
        for x1, y1, x2, y2, color, plate in static_cars:
            _draw_car(frame, x1, y1, x2, y2, color, plate)

        # Passing car driving through the aisle (should NOT trigger violation)
        pass_x = 40 + int((idx / max(1, num_frames - 1)) * 680)
        _draw_car(frame, pass_x, 225, pass_x + 115, 295, (200, 175, 60), "PAS-321")

        # Car parked in No-Parking zone from frame 15 onward
        if idx >= 15:
            _draw_car(frame, 672, 368, 752, 475, (140, 60, 180), "NOP-777")

        writer.write(frame)

    writer.release()
    return out_path


def ensure_local_demo_assets(data_dir: str | Path = "data") -> dict:
    """Create local sample image, video, and zones.json if missing."""
    data_dir = Path(data_dir)
    zones_path = data_dir / "zones.json"
    img_path = data_dir / "sample_parking_lot.png"
    vid_path = data_dir / "sample_parking_lot.mp4"

    if not zones_path.exists():
        save_zones(default_demo_zones(), zones_path)
    if not img_path.exists():
        generate_sample_image(img_path)
    if not vid_path.exists():
        generate_sample_video(vid_path)

    return {
        "zones": zones_path,
        "image": img_path,
        "video": vid_path,
    }
