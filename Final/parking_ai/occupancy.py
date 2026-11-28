"""CampusPark AI occupancy calculation, temporal smoothing, and recommendations."""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Deque, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np

from parking_ai.detector import VehicleDetection
from parking_ai.zones import ParkingZone, polygon_box_overlap

SpaceState = Literal["available", "occupied", "unknown"]
AvailabilityLevel = Literal[
    "Plenty of Parking",
    "Moderate Availability",
    "Limited Availability",
    "Full",
    "Unavailable",
]


def classify_availability_level(
    occupancy_rate: float,
    camera_status: str = "connected",
    available_spaces: int = 0,
    unknown_spaces: int = 0,
    total_capacity: int = 0,
) -> AvailabilityLevel:
    """Map occupancy rate to CampusPark AI availability levels."""
    if camera_status != "connected" or total_capacity <= 0 or unknown_spaces == total_capacity:
        return "Unavailable"
    if occupancy_rate >= 100.0 or (available_spaces == 0 and unknown_spaces == 0):
        return "Full"
    if occupancy_rate >= 80.0:
        return "Limited Availability"
    if occupancy_rate >= 50.0:
        return "Moderate Availability"
    return "Plenty of Parking"


def build_deterministic_recommendation(
    lot_name: str,
    level: AvailabilityLevel,
    available_spaces: int,
    occupancy_rate: float,
    camera_status: str = "connected",
    is_stale: bool = False,
) -> str:
    """Generate clear, actionable parking advice without external APIs."""
    if camera_status != "connected" or is_stale or level == "Unavailable":
        return "Live parking information is temporarily unavailable. Check alternative lots or verify on arrival."
    if level == "Full":
        return f"{lot_name} is currently full. Please choose an alternative campus parking lot."
    if level == "Limited Availability":
        return f"Parking at {lot_name} is becoming limited ({available_spaces} confirmed open). Consider an alternative lot."
    if level == "Moderate Availability":
        return f"Parking is available at {lot_name} ({available_spaces} open), though spaces are filling up."
    return f"Plenty of parking available at {lot_name} ({available_spaces} open, {occupancy_rate:.0f}% full). Good time to visit."


def generate_gemini_summary(lots_payload: List[dict]) -> Optional[str]:
    """Optionally call Google Gemini API with structured occupancy data (never raw video)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import json
        import urllib.request

        summary_data = [
            {
                "name": lot["name"],
                "total_capacity": lot["total_capacity"],
                "occupied_spaces": lot["occupied_spaces"],
                "available_spaces": lot["available_spaces"],
                "unknown_spaces": lot["unknown_spaces"],
                "occupancy_rate": lot["occupancy_rate"],
                "availability_level": lot["availability_level"],
                "camera_status": lot["camera_status"],
                "mode": lot["mode"],
            }
            for lot in lots_payload
        ]
        prompt = (
            "You are CampusPark AI, a helpful university parking assistant. "
            "Based ONLY on this structured real-time occupancy JSON, write a concise 2-sentence "
            "recommendation telling students and staff which lot to drive to right now and why. "
            "Do not invent numbers or claim to predict future availability.\n\n"
            f"Occupancy JSON:\n{json.dumps(summary_data, indent=2)}"
        )
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts:
                return parts[0].get("text", "").strip()
    except Exception:
        return None
    return None


@dataclass
class SmoothedSpaceResult:
    zone_id: str
    state: SpaceState
    confidence: float
    raw_occupied: Optional[bool]


class TemporalOccupancyAnalyzer:
    """Evaluates parking-space occupancy with temporal smoothing and driving-vehicle filtering."""

    def __init__(
        self,
        zones: Sequence[ParkingZone],
        overlap_threshold: float = 0.25,
        smoothing_window: int = 3,
        confidence_floor: float = 0.15,
    ) -> None:
        self.zones = list(zones)
        self.overlap_threshold = overlap_threshold
        self.smoothing_window = max(1, smoothing_window)
        self.confidence_floor = confidence_floor
        self._history: Dict[str, Deque[Optional[bool]]] = {
            z.id: deque(maxlen=self.smoothing_window)
            for z in self.zones
            if z.zone_type in ("slot", "handicapped")
        }
        self._last_state: Dict[str, SpaceState] = {
            z.id: "unknown" for z in self.zones if z.zone_type in ("slot", "handicapped")
        }

    def update_zones(self, zones: Sequence[ParkingZone]) -> None:
        self.zones = list(zones)
        valid_ids = {z.id for z in self.zones if z.zone_type in ("slot", "handicapped")}
        self._history = {
            zid: self._history.get(zid, deque(maxlen=self.smoothing_window))
            for zid in valid_ids
        }
        self._last_state = {zid: self._last_state.get(zid, "unknown") for zid in valid_ids}

    def evaluate(
        self,
        frame_shape: Tuple[int, int],
        detections: Sequence[VehicleDetection],
        slot_predictions: Optional[Dict[str, Tuple[bool, float]]] = None,
        poor_visibility: bool = False,
    ) -> Dict[str, SmoothedSpaceResult]:
        """Determine temporally smoothed state ('available', 'occupied', 'unknown') per slot."""
        parkable = [z for z in self.zones if z.zone_type in ("slot", "handicapped")]
        results: Dict[str, SmoothedSpaceResult] = {}

        # Ignore moving vehicles that are clearly driving through the aisle
        parked_detections = [d for d in detections if not d.is_moving]

        for z in parkable:
            if poor_visibility:
                self._history[z.id].append(None)
                self._last_state[z.id] = "unknown"
                results[z.id] = SmoothedSpaceResult(z.id, "unknown", 0.0, None)
                continue

            # Check bounding-box overlap with parked vehicles first
            best_overlap = 0.0
            best_conf = 0.0
            for det in parked_detections:
                ov = polygon_box_overlap(z, det.bbox, frame_shape)
                if ov > best_overlap:
                    best_overlap = ov
                    best_conf = det.confidence

            raw_occ: Optional[bool] = None
            conf = 0.90

            if best_overlap >= self.overlap_threshold:
                raw_occ = True
                conf = best_conf
            elif slot_predictions and z.id in slot_predictions:
                pred_occ, prob = slot_predictions[z.id]
                # Ambiguous band around 0.50 -> unknown if confidence too low
                certainty = abs(prob - 0.5) * 2.0
                if certainty < self.confidence_floor:
                    raw_occ = None
                    conf = prob
                else:
                    raw_occ = pred_occ
                    conf = prob if pred_occ else (1.0 - prob)
            else:
                raw_occ = False
                conf = 0.90

            hist = self._history[z.id]
            hist.append(raw_occ)

            # Temporal smoothing (majority vote over non-None observations)
            valid_obs = [o for o in hist if o is not None]
            if not valid_obs:
                smoothed: SpaceState = "unknown"
            else:
                occ_votes = sum(1 for o in valid_obs if o)
                avail_votes = len(valid_obs) - occ_votes
                if occ_votes > avail_votes:
                    smoothed = "occupied"
                elif avail_votes > occ_votes:
                    smoothed = "available"
                else:
                    # Tie-breaker: keep previous confirmed state if available, else current raw
                    prev = self._last_state.get(z.id, "unknown")
                    if prev in ("available", "occupied"):
                        smoothed = prev
                    else:
                        smoothed = "occupied" if raw_occ else "available"

            self._last_state[z.id] = smoothed
            results[z.id] = SmoothedSpaceResult(z.id, smoothed, round(conf, 3), raw_occ)

        return results


def draw_dev_overlay(
    frame: np.ndarray,
    zones: Sequence[ParkingZone],
    space_results: Dict[str, SmoothedSpaceResult],
    detections: Sequence[VehicleDetection],
) -> np.ndarray:
    """Render Developer View overlay with polygons, slot IDs, bboxes, confidence, and motion."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    font_scale = 0.45 if w <= 1000 else 0.35

    for z in zones:
        pts = z.to_numpy()
        if z.zone_type in ("slot", "handicapped"):
            sr = space_results.get(z.id)
            state = sr.state if sr else "unknown"
            if state == "available":
                color = (34, 197, 94)  # green
            elif state == "occupied":
                color = (68, 68, 239)  # red (BGR)
            else:
                color = (148, 163, 184)  # gray
        elif z.zone_type == "no_parking":
            color = (0, 165, 255)
        else:
            color = (40, 40, 220)

        cv2.polylines(vis, [pts], True, color, 2)
        cx, cy = z.center
        cv2.putText(
            vis,
            z.id,
            (max(2, cx - 12), max(12, cy + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        box_color = (245, 158, 11) if det.is_moving else (235, 130, 30)  # amber if driving, blue if parked
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        status_tag = "DRIVING" if det.is_moving else "PARKED"
        label = f"#{det.track_id} {det.label} {det.confidence:.0%} [{status_tag}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), box_color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return vis


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
