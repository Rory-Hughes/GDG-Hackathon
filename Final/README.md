# CampusPark AI — Find a spot before you arrive

CampusPark AI is a real-time, privacy-first campus parking availability system built with **FastAPI**, **React + Vite + Tailwind CSS**, **OpenCV**, **Ultralytics YOLO11**, and a custom-trained **SlotOccupancyNet CNN**.

## Architecture

```
Parking Camera / MP4 / Webcam
  → Configurable Frame Sampling (0.2–5.0 FPS, default 1.0 FPS)
  → AI Vehicle Detection & Tracking (YOLO11n + SlotOccupancyNet Hybrid + Motion Filter)
  → Temporal Occupancy Analyzer (Available / Occupied / Unknown + Smoothing)
  → FastAPI REST + WebSocket Backend + SQLite History
  → React Smart-City Dashboard + Developer CV View + Recommendation Engine
```

## Key Features
- **3 Configured Lots**:
  - **Campus North Lot A (`lot-a`)**: 11 mapped zones (`A1`–`A6`, `B1`–`B4`, `H1` ADA, plus `NP1` and `FL1` restricted zones) with `data/reference_lot_map.png`.
  - **Main Aerial Lot B (`lot-b`)**: Real 1080p parking lot footage (`data/real_lot/parking_1920_1080.mp4`, 396 mapped slots `S001`–`S396`) with `data/real_lot/reference_lot_map.png`.
  - **Engineering Annex Lot C (`lot-c`)**: 24-slot explicitly labeled Simulated Demo Lot for multi-lot comparison.
- **Interactive Physical Lot Map & Reference Image**: Color + icon + text accessible tiles aligned 1:1 to camera polygon coordinates, with a toggleable numbered slot reference map.
- **Developer & CV View**: Side-by-side original vs AI-annotated video, bounding boxes with confidence & `PARKED`/`DRIVING` labels, sampling rate slider (`0.2–5.0 FPS`), MP4 upload, simulation controls, visual polygon editor + JSON config, and Train/Val/Test benchmark metrics.
- **Both Ways**: Preserves the original Streamlit app (`app.py`) alongside the full-stack FastAPI + React/Vite/Tailwind application.
- **Privacy by Design**: No facial recognition, no license plate reading, no permanent raw footage storage. Availability is an estimate, not a reservation.

## Setup & Run Instructions

### 1. Python Backend
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`.

*(Optional)* Copy `.env.example` to `.env` and set `GEMINI_API_KEY` to enable natural-language multi-lot comparisons via Google Gemini. The app works 100% locally without it.

### 2. React Frontend
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```
Open `http://127.0.0.1:5173`.

### 3. Legacy Streamlit App (Optional)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Dataset & Evaluation (>95% Accuracy)
Generate/rebuild the Train/Val/Test splits, reference lot maps, and train `models/slot_classifier.pt`:
```powershell
.\.venv\Scripts\python.exe scripts/prepare_datasets.py
.\.venv\Scripts\python.exe scripts/evaluate_dataset.py
```
Measured evaluation results are saved to `data/reports/evaluation_results.json`.

## Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_campuspark.py -v
```

## Known Limitations
- Overhead 1080p drone footage (`lot-b`) uses `SlotOccupancyNet` patch classification because standard COCO YOLO weights are trained on street-level angles and miss tiny top-down cars.
- Availability counts are estimates subject to camera angle, severe weather, or complete occlusion; unknown/stale states are never reported as available.
