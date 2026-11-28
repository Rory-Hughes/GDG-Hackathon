"""Comprehensive automated tests for CampusPark AI CV pipeline, occupancy, and API."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.main import app, manager
from parking_ai.detector import ParkingDetector, VehicleDetection
from parking_ai.occupancy import (
    TemporalOccupancyAnalyzer,
    build_deterministic_recommendation,
    classify_availability_level,
)
from parking_ai.sample_data import _base_lot_canvas, _draw_car
from parking_ai.zones import default_demo_zones


def test_empty_partial_full_and_straddling_lot() -> None:
    zones = default_demo_zones()
    parkable = [z for z in zones if z.zone_type in ("slot", "handicapped")]
    analyzer = TemporalOccupancyAnalyzer(zones, smoothing_window=1)

    # 1. Empty lot
    res_empty = analyzer.evaluate((540, 960), [])
    assert all(r.state == "available" for r in res_empty.values())

    # 2. Partially occupied (A1, B2)
    dets_partial = [
        VehicleDetection(1, (92, 68, 163, 175), "car", 0.95),
        VehicleDetection(2, (207, 368, 278, 475), "car", 0.92),
    ]
    res_partial = analyzer.evaluate((540, 960), dets_partial)
    assert res_partial["A1"].state == "occupied"
    assert res_partial["B2"].state == "occupied"
    assert res_partial["A2"].state == "available"

    # 3. Vehicle occupying multiple parking spaces (straddling B3 & B4)
    dets_straddle = [VehicleDetection(3, (382, 368, 468, 475), "car", 0.91)]
    res_straddle = analyzer.evaluate((540, 960), dets_straddle)
    assert res_straddle["B3"].state == "occupied"
    assert res_straddle["B4"].state == "occupied"

    # 4. Fully occupied lot
    dets_full = [
        VehicleDetection(i + 1, z.bbox, "car", 0.95) for i, z in enumerate(parkable)
    ]
    res_full = analyzer.evaluate((540, 960), dets_full)
    assert all(r.state == "occupied" for r in res_full.values())


def test_vehicle_entering_leaving_with_temporal_smoothing() -> None:
    zones = default_demo_zones()
    analyzer = TemporalOccupancyAnalyzer(zones, smoothing_window=3)
    car_a1 = [VehicleDetection(1, (92, 68, 163, 175), "car", 0.95)]

    # Start empty (2 observations)
    analyzer.evaluate((540, 960), [])
    analyzer.evaluate((540, 960), [])
    assert analyzer.evaluate((540, 960), [])["A1"].state == "available"

    # Single-frame glitch should NOT flip A1 immediately
    assert analyzer.evaluate((540, 960), car_a1)["A1"].state == "available"
    # Second consecutive observation confirms vehicle entering
    assert analyzer.evaluate((540, 960), car_a1)["A1"].state == "occupied"

    # Vehicle leaving: 1 empty frame doesn't flip, 2 empty frames confirms leaving
    assert analyzer.evaluate((540, 960), [])["A1"].state == "occupied"
    assert analyzer.evaluate((540, 960), [])["A1"].state == "available"


def test_driving_vehicle_filtered_from_occupancy() -> None:
    zones = default_demo_zones()
    detector = ParkingDetector(backend="synthetic_cv", driving_speed_threshold=35.0)
    analyzer = TemporalOccupancyAnalyzer(zones, smoothing_window=1)

    base = _base_lot_canvas(zones)
    # Simulate a car driving across the aisle / clipping top of B1-B2 at 45 px/sec
    for step, x in enumerate([80, 125, 170]):
        frame = base.copy()
        _draw_car(frame, x, 260, x + 110, 365, (200, 175, 60), "DRV-999")
        dets = detector.detect(frame, use_tracker=True, timestamp_sec=float(step))

    assert any(d.is_moving for d in dets), "Moving car should be flagged as is_moving=True"
    res = analyzer.evaluate((540, 960), dets)
    assert all(r.state == "available" for r in res.values())


def test_poor_lighting_marks_unknown() -> None:
    zones = default_demo_zones()
    analyzer = TemporalOccupancyAnalyzer(zones, smoothing_window=1)
    res = analyzer.evaluate((540, 960), [], poor_visibility=True)
    assert all(r.state == "unknown" for r in res.values())
    level = classify_availability_level(0.0, "connected", 0, len(res), len(res))
    assert level == "Unavailable"


def test_availability_levels_and_stale_camera_warnings() -> None:
    assert classify_availability_level(25.0, "connected", 8, 0, 11) == "Plenty of Parking"
    assert classify_availability_level(65.0, "connected", 4, 0, 11) == "Moderate Availability"
    assert classify_availability_level(85.0, "connected", 2, 0, 11) == "Limited Availability"
    assert classify_availability_level(100.0, "connected", 0, 0, 11) == "Full"
    assert classify_availability_level(20.0, "disconnected", 8, 0, 11) == "Unavailable"

    rec_stale = build_deterministic_recommendation(
        "Lot A", "Plenty of Parking", 5, 50.0, camera_status="connected", is_stale=True
    )
    assert "temporarily unavailable" in rec_stale.lower()


def test_dataset_accuracy_above_93_percent() -> None:
    eval_path = ROOT / "data" / "reports" / "evaluation_results.json"
    assert eval_path.exists(), "Run scripts/train_on_yolov8_dataset.py first"
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        acc = data["splits"][split]["accuracy_pct"]
        assert acc >= 93.0, f"{split} accuracy {acc}% is below 93%"


def test_fastapi_endpoints_simulation_sampling_and_invalid_upload() -> None:
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200

        r_lots = client.get("/api/lots")
        assert r_lots.status_code == 200
        lots = r_lots.json()
        assert len(lots) >= 2

        # Sampling rate configuration (0.2 to 5.0 FPS)
        r_cfg = client.post("/api/lots/lot-a/mode", json={"sampling_fps": 2.5})
        assert r_cfg.status_code == 200
        assert r_cfg.json()["sampling_fps"] == 2.5

        # Simulation controls: full, empty, camera offline, reconnect
        r_full = client.post("/api/lots/lot-c/simulate", json={"action": "full_lot"})
        assert r_full.status_code == 200
        assert r_full.json()["occupancy_rate"] == 100.0
        assert r_full.json()["availability_level"] == "Full"

        r_empty = client.post("/api/lots/lot-c/simulate", json={"action": "empty_lot"})
        assert r_empty.status_code == 200
        assert r_empty.json()["occupancy_rate"] == 0.0
        assert r_empty.json()["availability_level"] == "Plenty of Parking"

        r_off = client.post("/api/lots/lot-c/simulate", json={"action": "camera_offline"})
        assert r_off.status_code == 200
        assert r_off.json()["camera_status"] == "disconnected"
        assert r_off.json()["availability_level"] == "Unavailable"
        assert r_off.json()["available_spaces"] == 0

        client.post("/api/lots/lot-c/simulate", json={"action": "camera_online"})

        # Invalid video upload returns 400
        r_bad = client.post(
            "/api/lots/lot-a/upload-video",
            files={"file": ("not_a_video.txt", b"hello", "text/plain")},
        )
        assert r_bad.status_code == 400

        # Stale data check
        with manager.lock:
            manager.lots["lot-c"].last_updated_epoch = time.time() - 120.0
        r_stale = client.get("/api/lots/lot-c")
        assert r_stale.status_code == 200
        assert r_stale.json()["is_stale"] is True
        assert r_stale.json()["availability_level"] == "Unavailable"

        # Occupancy slider endpoint
        r_slider = client.post("/api/lots/lot-c/set-occupancy", json={"occupancy_pct": 50.0})
        assert r_slider.status_code == 200
        assert r_slider.json()["occupied_spaces"] == 12

        # Dataset Explorer endpoints
        r_ds = client.get("/api/dataset/summary")
        assert r_ds.status_code == 200
        assert r_ds.json()["available"] is True
        r_item = client.get("/api/dataset/item?split=test&index=0")
        assert r_item.status_code == 200
        assert r_item.json()["total_capacity"] >= 1
        r_img = client.get("/api/dataset/image?split=test&index=0&annotated=true")
        assert r_img.status_code == 200

        # Live clip & image upload endpoints
        r_replay = client.get("/api/live-clip/replay")
        assert r_replay.status_code == 200
        assert len(r_replay.json()["spotIds"]) == 21
        r_vid = client.get("/api/live-clip/video")
        assert r_vid.status_code == 200

        sample_img_bytes = Path(ROOT / "data" / "sample_parking_lot.png").read_bytes()
        r_up = client.post(
            "/api/dataset/upload-image",
            files={"file": ("sample.png", sample_img_bytes, "image/png")},
        )
        assert r_up.status_code == 200
        assert "annotated_data_url" in r_up.json()
