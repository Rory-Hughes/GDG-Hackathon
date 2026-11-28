"""Local vehicle detection & tracking (Ultralytics YOLO + offline CV fallback)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from parking_ai.zones import box_overlap_ratio

# COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASS_IDS = [2, 3, 5, 7]
VEHICLE_LABELS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class VehicleDetection:
    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    label: str
    confidence: float
    speed_px_per_sec: float = 0.0
    is_moving: bool = False


class SimpleIoUTracker:
    """Lightweight IoU tracker used when a detector does not emit track IDs."""

    def __init__(self, iou_threshold: float = 0.35, max_missed: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: Dict[int, Tuple[Tuple[int, int, int, int], int]] = {}

    def update(self, detections: List[VehicleDetection]) -> List[VehicleDetection]:
        assigned: List[VehicleDetection] = []
        used_tracks = set()

        for det in detections:
            best_tid = None
            best_score = self.iou_threshold
            for tid, (prev_box, _) in self._tracks.items():
                if tid in used_tracks:
                    continue
                score = box_overlap_ratio(det.bbox, prev_box)
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1

            used_tracks.add(best_tid)
            self._tracks[best_tid] = (det.bbox, 0)
            assigned.append(
                VehicleDetection(
                    track_id=best_tid,
                    bbox=det.bbox,
                    label=det.label,
                    confidence=det.confidence,
                )
            )

        # Age out stale tracks
        stale = []
        for tid in list(self._tracks.keys()):
            if tid not in used_tracks:
                box, missed = self._tracks[tid]
                if missed + 1 > self.max_missed:
                    stale.append(tid)
                else:
                    self._tracks[tid] = (box, missed + 1)
        for tid in stale:
            del self._tracks[tid]

        return assigned


class ParkingDetector:
    """Unified local detector supporting Ultralytics YOLO and synthetic demo CV."""

    def __init__(
        self,
        backend: str = "yolo",
        model_path: str = "yolo11n.pt",
        conf: float = 0.25,
        driving_speed_threshold: float = 35.0,
    ) -> None:
        self.backend = backend
        self.model_path = model_path
        self.conf = conf
        self.driving_speed_threshold = driving_speed_threshold
        self._model = None
        self._tracker = SimpleIoUTracker()
        self._track_history: Dict[int, List[Tuple[float, float, float]]] = {}

        if self.backend == "yolo":
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)

    def _annotate_motion(
        self,
        detections: List[VehicleDetection],
        timestamp_sec: Optional[float],
    ) -> List[VehicleDetection]:
        if timestamp_sec is None:
            return detections
        updated: List[VehicleDetection] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            hist = self._track_history.setdefault(det.track_id, [])
            hist.append((timestamp_sec, cx, cy))
            if len(hist) > 8:
                hist.pop(0)
            speed = 0.0
            if len(hist) >= 2:
                t0, x0, y0 = hist[0]
                dt = max(1e-3, timestamp_sec - t0)
                dist = float(np.hypot(cx - x0, cy - y0))
                speed = dist / dt
            is_moving = len(hist) >= 2 and speed >= self.driving_speed_threshold
            updated.append(
                VehicleDetection(
                    track_id=det.track_id,
                    bbox=det.bbox,
                    label=det.label,
                    confidence=det.confidence,
                    speed_px_per_sec=round(speed, 1),
                    is_moving=is_moving,
                )
            )
        return updated

    def detect(
        self,
        frame: np.ndarray,
        use_tracker: bool = True,
        timestamp_sec: Optional[float] = None,
    ) -> List[VehicleDetection]:
        if self.backend == "synthetic_cv":
            raw = self._detect_synthetic(frame)
            tracked = self._tracker.update(raw) if use_tracker else raw
            return self._annotate_motion(tracked, timestamp_sec)

        if self._model is None:
            raise RuntimeError("YOLO model is not initialized.")

        if use_tracker:
            results = self._model.track(
                frame,
                persist=True,
                classes=VEHICLE_CLASS_IDS,
                conf=self.conf,
                verbose=False,
            )
        else:
            results = self._model.predict(
                frame,
                classes=VEHICLE_CLASS_IDS,
                conf=self.conf,
                verbose=False,
            )

        detections: List[VehicleDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
            cls_id = int(boxes.cls[i].item())
            conf_val = float(boxes.conf[i].item())
            tid = int(boxes.id[i].item()) if boxes.id is not None else (i + 1)
            detections.append(
                VehicleDetection(
                    track_id=tid,
                    bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                    label=VEHICLE_LABELS.get(cls_id, "vehicle"),
                    confidence=conf_val,
                )
            )
        return self._annotate_motion(detections, timestamp_sec)

    @staticmethod
    def _detect_synthetic(frame: np.ndarray) -> List[VehicleDetection]:
        """Fast local CV detector for the synthetic top-down parking lot."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Cars in synthetic lot have higher saturation or distinct brightness vs gray asphalt
        sat_mask = hsv[:, :, 1] > 45
        val_diff = np.abs(frame.mean(axis=2) - 60) > 45
        mask = np.logical_or(sat_mask, val_diff).astype(np.uint8) * 255

        # Exclude thin white/yellow lane lines via morphological opening
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[VehicleDetection] = []
        for idx, cnt in enumerate(contours, start=1):
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area < 3000 or w < 40 or h < 40:
                continue
            detections.append(
                VehicleDetection(
                    track_id=idx,
                    bbox=(x, y, x + w, y + h),
                    label="car",
                    confidence=0.95,
                )
            )
        return detections
