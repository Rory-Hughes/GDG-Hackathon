"""Parking occupancy, illegal parking dwell-time logic, privacy blur, and local reporting."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from parking_ai.detector import VehicleDetection
from parking_ai.zones import ParkingZone, polygon_box_overlap


@dataclass
class ViolationRecord:
    violation_id: str
    timestamp: str
    violation_type: str
    zone_id: str
    track_id: int
    dwell_seconds: float
    plate_text: str
    evidence_path: str
    status: str = "Pending Review"
    notes: str = ""


def load_violations(reports_path: str | Path) -> List[ViolationRecord]:
    path = Path(reports_path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [ViolationRecord(**item) for item in raw]


def save_violations(records: List[ViolationRecord], reports_path: str | Path) -> None:
    path = Path(reports_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")


def update_violation_status(
    reports_path: str | Path,
    violation_id: str,
    new_status: str,
    notes: str = "",
) -> None:
    records = load_violations(reports_path)
    for rec in records:
        if rec.violation_id == violation_id:
            rec.status = new_status
            if notes:
                rec.notes = notes
            break
    save_violations(records, reports_path)


def _blur_region(img: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    k = max(15, (min(x2 - x1, y2 - y1) // 3) | 1)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


class ParkingMonitor:
    """Evaluates slots, tracks violation dwell time, applies privacy blur, and saves evidence."""

    def __init__(
        self,
        zones: List[ParkingZone],
        dwell_threshold_sec: float = 3.0,
        overlap_threshold: float = 0.25,
        privacy_blur: bool = True,
        evidence_dir: str | Path = "data/evidence",
        reports_path: str | Path = "data/reports/violations.json",
    ) -> None:
        self.zones = zones
        self.dwell_threshold_sec = dwell_threshold_sec
        self.overlap_threshold = overlap_threshold
        self.privacy_blur = privacy_blur
        self.evidence_dir = Path(evidence_dir)
        self.reports_path = Path(reports_path)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        # (track_id, violation_type, zone_id) -> first_seen_sec
        self._dwell_start: Dict[Tuple[int, str, str], float] = {}
        self._reported_keys: set[Tuple[int, str, str]] = set()

    def process_frame(
        self,
        frame: np.ndarray,
        detections: List[VehicleDetection],
        current_time_sec: float,
    ) -> dict:
        annotated = frame.copy()
        h, w = frame.shape[:2]

        # 1. Classify parking slots (empty vs occupied)
        slot_statuses: Dict[str, str] = {}
        parkable_zones = [z for z in self.zones if z.zone_type in ("slot", "handicapped")]
        restricted_zones = [z for z in self.zones if z.zone_type in ("no_parking", "fire_lane")]

        for z in parkable_zones:
            occupied = any(
                polygon_box_overlap(z, det.bbox, (h, w)) >= self.overlap_threshold
                for det in detections
            )
            slot_statuses[z.id] = "occupied" if occupied else "empty"

        # 2. Check each vehicle for illegal parking
        active_violations: List[dict] = []
        offending_track_ids: set[int] = set()
        seen_keys_this_frame: set[Tuple[int, str, str]] = set()
        new_reports: List[ViolationRecord] = []

        for det in detections:
            violation_type: Optional[str] = None
            violation_zone_id: Optional[str] = None

            # Check fire lane / no-parking zones first
            for rz in restricted_zones:
                if polygon_box_overlap(rz, det.bbox, (h, w)) >= self.overlap_threshold:
                    violation_type = "Fire Lane" if rz.zone_type == "fire_lane" else "No Parking Zone"
                    violation_zone_id = rz.id
                    break

            # Check straddling across 2+ regular/ADA slots
            if violation_type is None:
                overlapped_slots = [
                    sz.id
                    for sz in parkable_zones
                    if polygon_box_overlap(sz, det.bbox, (h, w)) >= 0.20
                ]
                if len(overlapped_slots) >= 2:
                    violation_type = "Double Parked / Straddling"
                    violation_zone_id = "+".join(overlapped_slots[:2])

            if violation_type and violation_zone_id:
                key = (det.track_id, violation_type, violation_zone_id)
                seen_keys_this_frame.add(key)
                if key not in self._dwell_start:
                    self._dwell_start[key] = current_time_sec
                dwell = current_time_sec - self._dwell_start[key]

                is_confirmed = dwell >= self.dwell_threshold_sec
                if is_confirmed:
                    offending_track_ids.add(det.track_id)

                active_violations.append(
                    {
                        "track_id": det.track_id,
                        "bbox": det.bbox,
                        "violation_type": violation_type,
                        "zone_id": violation_zone_id,
                        "dwell_seconds": round(dwell, 1),
                        "confirmed": is_confirmed,
                    }
                )

                if is_confirmed and key not in self._reported_keys:
                    self._reported_keys.add(key)
                    rec = self._save_evidence_and_record(
                        frame=frame,
                        detections=detections,
                        offending_det=det,
                        violation_type=violation_type,
                        zone_id=violation_zone_id,
                        dwell=dwell,
                    )
                    new_reports.append(rec)

        # Clean up tracks that left
        for key in list(self._dwell_start.keys()):
            if key not in seen_keys_this_frame:
                del self._dwell_start[key]

        # 3. Privacy blur for non-offending vehicles on the annotated display
        if self.privacy_blur:
            for det in detections:
                if det.track_id not in offending_track_ids:
                    _blur_region(annotated, det.bbox)

        # 4. Draw zones
        for z in parkable_zones:
            is_empty = slot_statuses[z.id] == "empty"
            color = (40, 200, 80) if is_empty else (45, 65, 225)
            cv2.polylines(annotated, [z.to_numpy()], True, color, 2)
            x1, y1, _, _ = z.bbox
            cv2.putText(
                annotated,
                f"{z.id}: {'OPEN' if is_empty else 'FULL'}",
                (x1 + 4, y1 - 6 if y1 > 20 else y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2,
                cv2.LINE_AA,
            )

        for rz in restricted_zones:
            color = (0, 180, 255) if rz.zone_type == "no_parking" else (30, 30, 240)
            cv2.polylines(annotated, [rz.to_numpy()], True, color, 2)

        # 5. Draw violating vehicles prominently
        for v in active_violations:
            x1, y1, x2, y2 = v["bbox"]
            box_color = (0, 0, 255) if v["confirmed"] else (0, 165, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)
            status_tag = "VIOLATION" if v["confirmed"] else f"WAIT {v['dwell_seconds']}s"
            cv2.putText(
                annotated,
                f"{v['violation_type']} ({status_tag})",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
                cv2.LINE_AA,
            )

        empty_count = sum(1 for s in slot_statuses.values() if s == "empty")
        occupied_count = sum(1 for s in slot_statuses.values() if s == "occupied")

        # Summary banner
        cv2.rectangle(annotated, (10, 10), (470, 44), (20, 24, 30), -1)
        cv2.putText(
            annotated,
            f"Open: {empty_count} | Occupied: {occupied_count} | Alerts: {sum(1 for v in active_violations if v['confirmed'])}",
            (20, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

        return {
            "annotated_frame": annotated,
            "empty_slots": empty_count,
            "occupied_slots": occupied_count,
            "total_slots": len(parkable_zones),
            "slot_statuses": slot_statuses,
            "active_violations": active_violations,
            "new_reports": new_reports,
        }

    def _save_evidence_and_record(
        self,
        frame: np.ndarray,
        detections: List[VehicleDetection],
        offending_det: VehicleDetection,
        violation_type: str,
        zone_id: str,
        dwell: float,
    ) -> ViolationRecord:
        evidence_img = frame.copy()
        if self.privacy_blur:
            for det in detections:
                if det.track_id != offending_det.track_id:
                    _blur_region(evidence_img, det.bbox)

        x1, y1, x2, y2 = offending_det.bbox
        cv2.rectangle(evidence_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        now = datetime.now()
        ts_str = now.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            evidence_img,
            f"{violation_type} | Zone: {zone_id} | {ts_str}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        vid = uuid.uuid4().hex[:8]
        filename = f"violation_{now.strftime('%Y%m%d_%H%M%S')}_{vid}.jpg"
        ev_path = self.evidence_dir / filename
        cv2.imwrite(str(ev_path), evidence_img)

        record = ViolationRecord(
            violation_id=vid,
            timestamp=ts_str,
            violation_type=violation_type,
            zone_id=zone_id,
            track_id=offending_det.track_id,
            dwell_seconds=round(dwell, 1),
            plate_text=f"LOCAL-{offending_det.track_id:03d}",
            evidence_path=str(ev_path),
            status="Pending Review",
        )
        existing = load_violations(self.reports_path)
        existing.append(record)
        save_violations(existing, self.reports_path)
        return record
