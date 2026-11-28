"""Multi-lot real-time CV & simulation engine for CampusPark AI."""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.storage import OccupancyStorage
from parking_ai.detector import ParkingDetector, VehicleDetection
from parking_ai.occupancy import (
    SmoothedSpaceResult,
    TemporalOccupancyAnalyzer,
    build_deterministic_recommendation,
    classify_availability_level,
    draw_dev_overlay,
    generate_gemini_summary,
    utc_now_iso,
)
from parking_ai.sample_data import ensure_local_demo_assets
from parking_ai.slot_classifier import SlotClassifier
from parking_ai.zones import ParkingZone, default_demo_zones, load_zones, save_zones


@dataclass
class LotRuntime:
    lot_id: str
    name: str
    subtitle: str
    zones_path: Path
    zones: List[ParkingZone]
    analyzer: TemporalOccupancyAnalyzer
    mode: str = "ai_video"  # ai_video | webcam | simulation
    detector_backend: str = "hybrid"  # hybrid | yolo | synthetic_cv
    sampling_fps: float = 1.0
    video_path: Optional[str] = None
    webcam_index: int = 0
    reference_image_path: Optional[Path] = None
    frame_width: int = 960
    frame_height: int = 540
    camera_status: str = "connected"  # connected | disconnected | error
    status_message: str = "Live AI analysis active"
    last_updated: str = field(default_factory=utc_now_iso)
    last_updated_epoch: float = field(default_factory=time.time)
    latency_ms: float = 0.0
    effective_fps: float = 1.0
    avg_confidence: float = 0.92
    latest_raw_jpeg: Optional[bytes] = None
    latest_annotated_jpeg: Optional[bytes] = None
    latest_detections: List[dict] = field(default_factory=list)
    space_states: Dict[str, SmoothedSpaceResult] = field(default_factory=dict)
    sim_occupied_ids: set = field(default_factory=set)
    sim_offline: bool = False
    cap: Optional[cv2.VideoCapture] = None
    video_frame_idx: int = 0
    last_processed_epoch: float = 0.0
    last_history_epoch: float = 0.0


def _encode_jpeg(frame: np.ndarray, max_width: int = 1280) -> bytes:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else b""


class LotManager:
    """Thread-safe coordinator for multiple campus parking lots."""

    def __init__(self, root_dir: str | Path = ".") -> None:
        self.root = Path(root_dir).resolve()
        self.data_dir = self.root / "data"
        self.storage = OccupancyStorage(self.data_dir / "campuspark.db")
        self.lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._yolo_detector: Optional[ParkingDetector] = None
        self._synth_detector = ParkingDetector(backend="synthetic_cv")
        self._slot_classifier = SlotClassifier(self.root / "models" / "slot_classifier.pt")
        self.lots: Dict[str, LotRuntime] = {}
        self._init_lots()

    def _get_yolo(self) -> ParkingDetector:
        if self._yolo_detector is None:
            self._yolo_detector = ParkingDetector(
                backend="yolo",
                model_path=str(self.root / "yolo11n.pt"),
                conf=0.25,
            )
        return self._yolo_detector

    def _init_lots(self) -> None:
        assets = ensure_local_demo_assets(self.data_dir)
        zones_a_path = self.data_dir / "zones.json"
        zones_a = load_zones(zones_a_path) if zones_a_path.exists() else default_demo_zones()
        lot_a = LotRuntime(
            lot_id="lot-a",
            name="Campus North Lot A",
            subtitle="Simulated Live CCTV • Student & ADA Zones",
            zones_path=zones_a_path,
            zones=zones_a,
            analyzer=TemporalOccupancyAnalyzer(zones_a, smoothing_window=3),
            mode="ai_video",
            detector_backend="synthetic_cv",
            sampling_fps=1.0,
            video_path=str(assets["video"]),
            reference_image_path=self.data_dir / "reference_lot_map.png",
            frame_width=960,
            frame_height=540,
        )
        self.lots["lot-a"] = lot_a

        real_dir = self.data_dir / "real_lot"
        real_zones_path = real_dir / "zones.json"
        real_vid = real_dir / "parking_1920_1080.mp4"
        if real_zones_path.exists() and real_vid.exists():
            zones_b = load_zones(real_zones_path)
            lot_b = LotRuntime(
                lot_id="lot-b",
                name="Main Aerial Lot B",
                subtitle="Real 1080p Parking Footage • SlotOccupancyNet CNN",
                zones_path=real_zones_path,
                zones=zones_b,
                analyzer=TemporalOccupancyAnalyzer(zones_b, smoothing_window=3),
                mode="ai_video",
                detector_backend="hybrid",
                sampling_fps=1.0,
                video_path=str(real_vid),
                reference_image_path=real_dir / "reference_lot_map.png",
                frame_width=1920,
                frame_height=1080,
            )
            self.lots["lot-b"] = lot_b

        # Lot C: Simulated Demo Lot (24 spaces) for multi-lot comparison
        zones_c: List[ParkingZone] = []
        for idx in range(24):
            row = idx // 8
            col = idx % 8
            x1 = 60 + col * 105
            y1 = 70 + row * 150
            zid = f"C{idx + 1:02d}"
            zones_c.append(
                ParkingZone(
                    id=zid,
                    name=f"Slot {zid}",
                    zone_type="slot",
                    points=[(x1, y1), (x1 + 85, y1), (x1 + 85, y1 + 115), (x1, y1 + 115)],
                )
            )
        zones_c_path = self.data_dir / "lot_c_zones.json"
        if not zones_c_path.exists():
            save_zones(zones_c, zones_c_path)
        lot_c = LotRuntime(
            lot_id="lot-c",
            name="Engineering Annex Lot C",
            subtitle="Simulated Demo Lot • Multi-Lot Comparison",
            zones_path=zones_c_path,
            zones=zones_c,
            analyzer=TemporalOccupancyAnalyzer(zones_c, smoothing_window=1),
            mode="simulation",
            detector_backend="simulation",
            sampling_fps=1.0,
            frame_width=960,
            frame_height=540,
            sim_occupied_ids={f"C{i:02d}" for i in range(1, 10)},
        )
        self.lots["lot-c"] = lot_c

        # Lot D: Matchbox Cars Dataset Live Testbed (composed from held-out test ROIs)
        mb_dir = self.data_dir / "matchbox_lot"
        mb_zones_path = mb_dir / "zones.json"
        mb_vid = mb_dir / "matchbox_lot.mp4"
        if mb_zones_path.exists() and mb_vid.exists():
            zones_d = load_zones(mb_zones_path)
            lot_d = LotRuntime(
                lot_id="lot-d",
                name="Matchbox Cars Dataset Lot",
                subtitle="Held-Out Test ROIs • SlotOccupancyNet CNN",
                zones_path=mb_zones_path,
                zones=zones_d,
                analyzer=TemporalOccupancyAnalyzer(zones_d, smoothing_window=2),
                mode="ai_video",
                detector_backend="hybrid",
                sampling_fps=1.0,
                video_path=str(mb_vid),
                reference_image_path=mb_dir / "reference_lot_map.png",
                frame_width=960,
                frame_height=540,
            )
            self.lots["lot-d"] = lot_d

        # Run one initial synchronous tick so every lot has valid initial data immediately
        for lot in self.lots.values():
            self._step_lot(lot)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self.lock:
            for lot in self.lots.values():
                if lot.cap is not None:
                    lot.cap.release()
                    lot.cap = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.time()
            with self.lock:
                for lot in self.lots.values():
                    interval = 1.0 / max(0.2, min(5.0, lot.sampling_fps))
                    if now - lot.last_processed_epoch >= interval:
                        try:
                            self._step_lot(lot)
                        except Exception as exc:
                            lot.camera_status = "error"
                            lot.status_message = f"Processing error: {exc}"
            time.sleep(0.1)

    def _open_capture(self, lot: LotRuntime) -> Optional[cv2.VideoCapture]:
        if lot.mode == "webcam":
            cap = cv2.VideoCapture(lot.webcam_index)
            if not cap.isOpened():
                cap.release()
                return None
            return cap
        if lot.video_path and Path(lot.video_path).exists():
            cap = cv2.VideoCapture(lot.video_path)
            if not cap.isOpened():
                cap.release()
                return None
            return cap
        return None

    def _step_lot(self, lot: LotRuntime) -> None:
        now = time.time()
        lot.last_processed_epoch = now
        parkable = [z for z in lot.zones if z.zone_type in ("slot", "handicapped")]

        if lot.mode == "simulation":
            if lot.sim_offline:
                lot.camera_status = "disconnected"
                lot.status_message = "Simulated camera offline"
                for z in parkable:
                    lot.space_states[z.id] = SmoothedSpaceResult(z.id, "unknown", 0.0, None)
                return

            lot.camera_status = "connected"
            lot.status_message = "Simulation Mode (explicitly simulated occupancy)"
            lot.latency_ms = round(random.uniform(4.0, 12.0), 1)
            lot.effective_fps = lot.sampling_fps
            lot.avg_confidence = 0.99
            for z in parkable:
                state = "occupied" if z.id in lot.sim_occupied_ids else "available"
                lot.space_states[z.id] = SmoothedSpaceResult(z.id, state, 0.99, state == "occupied")
            lot.last_updated = utc_now_iso()
            lot.last_updated_epoch = now
            self._maybe_record_history(lot, now)
            return

        # AI Video or Webcam Mode
        if lot.cap is None:
            lot.cap = self._open_capture(lot)
        if lot.cap is None:
            lot.camera_status = "disconnected"
            lot.status_message = "Camera or video source unavailable"
            for z in parkable:
                lot.space_states[z.id] = SmoothedSpaceResult(z.id, "unknown", 0.0, None)
            return

        ok, frame = lot.cap.read()
        if not ok or frame is None:
            if lot.mode == "ai_video":
                # Loop recorded video seamlessly as simulated live feed
                lot.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                lot.video_frame_idx = 0
                ok, frame = lot.cap.read()
            if not ok or frame is None:
                lot.camera_status = "disconnected"
                lot.status_message = "Camera stream disconnected"
                return

        # Advance video frame proportionally to sampling_fps vs source FPS for realistic playback speed
        if lot.mode == "ai_video":
            src_fps = lot.cap.get(cv2.CAP_PROP_FPS) or 15.0
            total_frames = int(lot.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step_frames = max(1, int(round(src_fps / max(0.2, lot.sampling_fps))))
            if total_frames > 0:
                lot.video_frame_idx = (lot.video_frame_idx + step_frames) % total_frames
                lot.cap.set(cv2.CAP_PROP_POS_FRAMES, lot.video_frame_idx)

        h, w = frame.shape[:2]
        lot.frame_width = w
        lot.frame_height = h

        t0 = time.perf_counter()
        detections: List[VehicleDetection] = []
        slot_preds: Optional[Dict[str, Tuple[bool, float]]] = None

        if lot.detector_backend == "synthetic_cv":
            detections = self._synth_detector.detect(frame, use_tracker=True, timestamp_sec=now)
        elif lot.detector_backend == "yolo":
            detections = self._get_yolo().detect(frame, use_tracker=True, timestamp_sec=now)
        else:  # hybrid
            slot_preds = self._slot_classifier.predict_zones(frame, lot.zones)
            # Also run YOLO on smaller lots for bounding-box visualization if < 30 slots
            if len(parkable) <= 30:
                detections = self._get_yolo().detect(frame, use_tracker=True, timestamp_sec=now)

        # Check poor visibility (e.g. lens covered / pitch black frame)
        mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        poor_vis = mean_luma < 12.0

        lot.space_states = lot.analyzer.evaluate(
            (h, w),
            detections,
            slot_predictions=slot_preds,
            poor_visibility=poor_vis,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lot.latency_ms = round(dt_ms, 1)
        lot.effective_fps = round(min(lot.sampling_fps, 1000.0 / max(1.0, dt_ms)), 2)
        lot.camera_status = "connected"
        lot.status_message = (
            "Poor visibility warning — spaces marked unknown"
            if poor_vis
            else f"AI pipeline active ({lot.detector_backend})"
        )
        lot.last_updated = utc_now_iso()
        lot.last_updated_epoch = now

        confs = [sr.confidence for sr in lot.space_states.values() if sr.confidence > 0]
        lot.avg_confidence = round(float(np.mean(confs)) if confs else 0.0, 3)

        lot.latest_detections = [
            {
                "track_id": d.track_id,
                "bbox": list(d.bbox),
                "label": d.label,
                "confidence": round(d.confidence, 3),
                "speed_px_per_sec": d.speed_px_per_sec,
                "is_moving": d.is_moving,
            }
            for d in detections
        ]

        annotated = draw_dev_overlay(frame, lot.zones, lot.space_states, detections)
        lot.latest_raw_jpeg = _encode_jpeg(frame)
        lot.latest_annotated_jpeg = _encode_jpeg(annotated)
        self._maybe_record_history(lot, now)

    def _maybe_record_history(self, lot: LotRuntime, now: float) -> None:
        if now - lot.last_history_epoch < 5.0:
            return
        lot.last_history_epoch = now
        summary = self._serialize_lot_summary(lot)
        self.storage.record_snapshot(
            lot_id=lot.lot_id,
            timestamp=summary["last_updated"],
            total_capacity=summary["total_capacity"],
            occupied_spaces=summary["occupied_spaces"],
            available_spaces=summary["available_spaces"],
            unknown_spaces=summary["unknown_spaces"],
            occupancy_rate=summary["occupancy_rate"],
        )

    def _serialize_lot_summary(self, lot: LotRuntime) -> dict:
        parkable = [z for z in lot.zones if z.zone_type in ("slot", "handicapped")]
        total = len(parkable)
        occupied = sum(
            1 for z in parkable if lot.space_states.get(z.id) and lot.space_states[z.id].state == "occupied"
        )
        available = sum(
            1 for z in parkable if lot.space_states.get(z.id) and lot.space_states[z.id].state == "available"
        )
        unknown = total - occupied - available
        rate = round((occupied / total) * 100.0, 1) if total > 0 else 0.0
        stale_sec = time.time() - lot.last_updated_epoch
        is_stale = stale_sec > max(12.0, (3.0 / max(0.2, lot.sampling_fps)) + 5.0)
        level = classify_availability_level(
            rate,
            camera_status=lot.camera_status if not is_stale else "disconnected",
            available_spaces=available,
            unknown_spaces=unknown,
            total_capacity=total,
        )
        rec = build_deterministic_recommendation(
            lot.name,
            level,
            available,
            rate,
            camera_status=lot.camera_status,
            is_stale=is_stale,
        )
        return {
            "lot_id": lot.lot_id,
            "name": lot.name,
            "subtitle": lot.subtitle,
            "mode": lot.mode,
            "detector_backend": lot.detector_backend,
            "sampling_fps": lot.sampling_fps,
            "total_capacity": total,
            "occupied_spaces": occupied,
            "available_spaces": available,
            "unknown_spaces": unknown,
            "occupancy_rate": rate,
            "availability_level": level,
            "recommendation": rec,
            "camera_status": lot.camera_status,
            "status_message": lot.status_message,
            "is_stale": is_stale,
            "last_updated": lot.last_updated,
            "latency_ms": lot.latency_ms,
            "effective_fps": lot.effective_fps,
            "avg_confidence": lot.avg_confidence,
            "frame_width": lot.frame_width,
            "frame_height": lot.frame_height,
        }

    def list_lots(self) -> List[dict]:
        with self.lock:
            summaries = [self._serialize_lot_summary(l) for l in self.lots.values()]
        # Pick best recommended lot (connected, not stale, highest available spaces)
        best_id = None
        best_avail = -1
        for s in summaries:
            if s["camera_status"] == "connected" and not s["is_stale"] and s["available_spaces"] > best_avail:
                best_avail = s["available_spaces"]
                best_id = s["lot_id"]
        for s in summaries:
            s["is_recommended"] = (s["lot_id"] == best_id and best_avail > 0)
        return summaries

    def get_lot_detail(self, lot_id: str) -> dict:
        with self.lock:
            lot = self.lots[lot_id]
            summary = self._serialize_lot_summary(lot)
            spaces = []
            for z in lot.zones:
                sr = lot.space_states.get(z.id)
                spaces.append(
                    {
                        "id": z.id,
                        "name": z.name,
                        "zone_type": z.zone_type,
                        "points": z.points,
                        "bbox": list(z.bbox),
                        "state": sr.state if sr else ("restricted" if z.zone_type in ("no_parking", "fire_lane") else "unknown"),
                        "confidence": sr.confidence if sr else 0.0,
                    }
                )
            detections = list(lot.latest_detections)
        history = self.storage.get_history(lot_id, limit=30)
        return {
            **summary,
            "spaces": spaces,
            "detections": detections,
            "history": history,
        }

    def get_frame_bytes(self, lot_id: str, kind: str = "annotated") -> Optional[bytes]:
        with self.lock:
            lot = self.lots[lot_id]
            if kind == "raw":
                return lot.latest_raw_jpeg
            return lot.latest_annotated_jpeg

    def get_reference_image_path(self, lot_id: str) -> Optional[Path]:
        with self.lock:
            lot = self.lots[lot_id]
            return lot.reference_image_path

    def configure_lot(
        self,
        lot_id: str,
        mode: Optional[str] = None,
        sampling_fps: Optional[float] = None,
        detector_backend: Optional[str] = None,
        video_path: Optional[str] = None,
    ) -> dict:
        with self.lock:
            lot = self.lots[lot_id]
            if sampling_fps is not None:
                lot.sampling_fps = max(0.2, min(5.0, float(sampling_fps)))
            if detector_backend is not None:
                lot.detector_backend = detector_backend
            if video_path is not None:
                lot.video_path = video_path
                if lot.cap is not None:
                    lot.cap.release()
                    lot.cap = None
            if mode is not None and mode != lot.mode:
                lot.mode = mode
                if lot.cap is not None:
                    lot.cap.release()
                    lot.cap = None
                lot.sim_offline = False
            self._step_lot(lot)
        return self.get_lot_detail(lot_id)

    def set_occupancy_pct(self, lot_id: str, pct: float) -> dict:
        with self.lock:
            lot = self.lots[lot_id]
            lot.mode = "simulation"
            lot.sim_offline = False
            parkable_ids = [z.id for z in lot.zones if z.zone_type in ("slot", "handicapped")]
            target_occ = int(round((max(0.0, min(100.0, pct)) / 100.0) * len(parkable_ids)))
            lot.sim_occupied_ids = set(parkable_ids[:target_occ])
            self._step_lot(lot)
        return self.get_lot_detail(lot_id)

    def simulate_action(self, lot_id: str, action: str) -> dict:
        with self.lock:
            lot = self.lots[lot_id]
            lot.mode = "simulation"
            parkable_ids = [z.id for z in lot.zones if z.zone_type in ("slot", "handicapped")]
            if action == "camera_offline":
                lot.sim_offline = True
            elif action == "camera_online":
                lot.sim_offline = False
            elif action == "empty_lot":
                lot.sim_offline = False
                lot.sim_occupied_ids.clear()
            elif action == "full_lot":
                lot.sim_offline = False
                lot.sim_occupied_ids = set(parkable_ids)
            elif action == "vehicle_enter":
                lot.sim_offline = False
                avail = [zid for zid in parkable_ids if zid not in lot.sim_occupied_ids]
                if avail:
                    lot.sim_occupied_ids.add(avail[0])
            elif action == "vehicle_leave":
                lot.sim_offline = False
                if lot.sim_occupied_ids:
                    lot.sim_occupied_ids.pop()
            elif action == "increase_occupancy":
                lot.sim_offline = False
                avail = [zid for zid in parkable_ids if zid not in lot.sim_occupied_ids]
                add_n = max(1, len(parkable_ids) // 4)
                for zid in avail[:add_n]:
                    lot.sim_occupied_ids.add(zid)
            self._step_lot(lot)
        return self.get_lot_detail(lot_id)

    def update_zones(self, lot_id: str, zones_data: List[dict]) -> dict:
        new_zones = [
            ParkingZone(
                id=z["id"],
                name=z.get("name", z["id"]),
                zone_type=z.get("zone_type", "slot"),
                points=[(int(p[0]), int(p[1])) for p in z["points"]],
            )
            for z in zones_data
        ]
        with self.lock:
            lot = self.lots[lot_id]
            lot.zones = new_zones
            lot.analyzer.update_zones(new_zones)
            save_zones(new_zones, lot.zones_path)
            self._step_lot(lot)
        return self.get_lot_detail(lot_id)

    def get_recommendations(self, use_gemini: bool = False) -> dict:
        lots = self.list_lots()
        best = next((l for l in lots if l.get("is_recommended")), None)
        gemini_text = generate_gemini_summary(lots) if use_gemini else None
        return {
            "best_lot_id": best["lot_id"] if best else None,
            "best_lot_name": best["name"] if best else None,
            "deterministic_summary": (
                best["recommendation"]
                if best
                else "No confirmed available parking lots found right now."
            ),
            "gemini_summary": gemini_text,
            "disclaimer": "Parking availability is an AI estimate and not a reservation or guarantee.",
        }
