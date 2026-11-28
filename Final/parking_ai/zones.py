"""Zone definitions, geometry helpers, and overlap/straddling logic."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Literal, Sequence, Tuple

import cv2
import numpy as np

ZoneType = Literal["slot", "no_parking", "fire_lane", "handicapped"]


@dataclass
class ParkingZone:
    """Represents a mapped polygon zone in a fixed camera view."""

    id: str
    name: str
    zone_type: ZoneType
    points: List[Tuple[int, int]]  # [(x1, y1), (x2, y2), ...]

    def to_numpy(self) -> np.ndarray:
        return np.array(self.points, dtype=np.int32)

    @property
    def center(self) -> Tuple[int, int]:
        pts = np.array(self.points, dtype=np.float32)
        cx, cy = pts.mean(axis=0)
        return int(cx), int(cy)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return min(xs), min(ys), max(xs), max(ys)


def box_overlap_ratio(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Return intersection area divided by the smaller box's area."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(min(area_a, area_b))


def polygon_box_overlap(
    zone: ParkingZone,
    box: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int] | None = None,
) -> float:
    """Compute fraction of the smaller of (zone, box) that overlaps."""
    bx1, by1, bx2, by2 = box
    zx1, zy1, zx2, zy2 = zone.bbox
    if bx2 <= zx1 or bx1 >= zx2 or by2 <= zy1 or by1 >= zy2:
        return 0.0

    # Local bounding canvas for fast exact mask overlap
    ox1 = max(0, min(bx1, zx1))
    oy1 = max(0, min(by1, zy1))
    ox2 = max(bx2, zx2)
    oy2 = max(by2, zy2)
    if frame_shape is not None:
        h, w = frame_shape[:2]
        ox2 = min(w, ox2)
        oy2 = min(h, oy2)

    cw, ch = max(1, ox2 - ox1), max(1, oy2 - oy1)
    z_mask = np.zeros((ch, cw), dtype=np.uint8)
    b_mask = np.zeros((ch, cw), dtype=np.uint8)

    shifted_pts = np.array([(x - ox1, y - oy1) for x, y in zone.points], dtype=np.int32)
    cv2.fillPoly(z_mask, [shifted_pts], 1)
    cv2.rectangle(
        b_mask,
        (max(0, bx1 - ox1), max(0, by1 - oy1)),
        (max(0, bx2 - ox1), max(0, by2 - oy1)),
        1,
        -1,
    )

    inter = int(np.logical_and(z_mask, b_mask).sum())
    if inter == 0:
        return 0.0
    z_area = max(1, int(z_mask.sum()))
    b_area = max(1, int(b_mask.sum()))
    return inter / float(min(z_area, b_area))


def save_zones(zones: Iterable[ParkingZone], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(z) for z in zones]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_zones(path: str | Path) -> List[ParkingZone]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        ParkingZone(
            id=item["id"],
            name=item["name"],
            zone_type=item["zone_type"],
            points=[tuple(pt) for pt in item["points"]],
        )
        for item in data
    ]


def default_demo_zones() -> List[ParkingZone]:
    """Default 960x540 parking lot layout matching sample_data.py."""
    zones: List[ParkingZone] = []
    # Top row: 6 regular parking slots (A1 - A6)
    for i in range(6):
        x1 = 80 + i * 115
        x2 = x1 + 95
        zones.append(
            ParkingZone(
                id=f"A{i + 1}",
                name=f"Slot A{i + 1}",
                zone_type="slot",
                points=[(x1, 55), (x2, 55), (x2, 185), (x1, 185)],
            )
        )

    # Bottom row: 4 regular slots (B1 - B4) + 1 handicapped (H1) + 1 no-parking (NP1)
    for i in range(4):
        x1 = 80 + i * 115
        x2 = x1 + 95
        zones.append(
            ParkingZone(
                id=f"B{i + 1}",
                name=f"Slot B{i + 1}",
                zone_type="slot",
                points=[(x1, 355), (x2, 355), (x2, 485), (x1, 485)],
            )
        )

    zones.append(
        ParkingZone(
            id="H1",
            name="Handicapped H1",
            zone_type="handicapped",
            points=[(540, 355), (635, 355), (635, 485), (540, 485)],
        )
    )
    zones.append(
        ParkingZone(
            id="NP1",
            name="No Parking Zone",
            zone_type="no_parking",
            points=[(655, 355), (770, 355), (770, 485), (655, 485)],
        )
    )
    zones.append(
        ParkingZone(
            id="FL1",
            name="Fire Lane",
            zone_type="fire_lane",
            points=[(800, 55), (905, 55), (905, 485), (800, 485)],
        )
    )
    return zones


def extract_zones_from_mask(
    mask_path: str | Path,
    min_area: int = 200,
    row_tolerance: int = 22,
) -> List[ParkingZone]:
    """Extract ordered parking slot polygons from a binary mask image."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask image not found: {mask_path}")

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
    raw_boxes: List[Tuple[int, int, int, int]] = []
    for idx in range(1, num_labels):
        x, y, w, h, area = stats[idx]
        if int(area) >= min_area:
            raw_boxes.append((int(x), int(y), int(w), int(h)))

    # Sort top-to-bottom into rows, then left-to-right within each row
    raw_boxes.sort(key=lambda b: (b[1] // row_tolerance, b[0]))

    zones: List[ParkingZone] = []
    for i, (x, y, w, h) in enumerate(raw_boxes, start=1):
        slot_id = f"S{i:03d}"
        zones.append(
            ParkingZone(
                id=slot_id,
                name=f"Slot {slot_id}",
                zone_type="slot",
                points=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
            )
        )
    return zones


def generate_reference_image(
    image_path: str | Path,
    zones: Sequence[ParkingZone],
    out_path: str | Path,
) -> Path:
    """Render a reference parking lot image with numbered slot overlays."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Base image not found: {image_path}")

    overlay = img.copy()
    h, w = img.shape[:2]
    font_scale = 0.48 if w <= 1000 else 0.36
    thickness = 1

    for z in zones:
        pts = z.to_numpy()
        if z.zone_type == "slot":
            color = (34, 197, 94)  # green
        elif z.zone_type == "handicapped":
            color = (245, 158, 11)  # amber/blue-ish
        elif z.zone_type == "no_parking":
            color = (0, 165, 255)
        else:
            color = (60, 60, 230)

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(img, [pts], True, color, 2)

        cx, cy = z.center
        label = z.id
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx = max(2, min(w - tw - 4, cx - tw // 2))
        ty = max(th + 2, min(h - 2, cy + th // 2))
        cv2.rectangle(img, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (15, 23, 42), -1)
        cv2.putText(
            img,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    blended = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), blended)
    return out
