"""CampusPark AI FastAPI application (REST + WebSocket)."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.dataset_explorer import DatasetExplorer
from backend.engine import LotManager

ROOT = Path(__file__).resolve().parent.parent
manager = LotManager(ROOT)
explorer = DatasetExplorer(ROOT, manager._slot_classifier)


@asynccontextmanager
async def lifespan(_: FastAPI):
    manager.start()
    try:
        yield
    finally:
        manager.stop()


app = FastAPI(
    title="CampusPark AI API",
    description="Intelligent Real-Time Campus Parking System — Find a spot before you arrive.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModeConfigRequest(BaseModel):
    mode: Optional[str] = Field(None, pattern="^(ai_video|webcam|simulation)$")
    sampling_fps: Optional[float] = Field(None, ge=0.2, le=5.0)
    detector_backend: Optional[str] = Field(None, pattern="^(hybrid|yolo|synthetic_cv|simulation)$")


class SimulateRequest(BaseModel):
    action: str = Field(
        ...,
        pattern="^(vehicle_enter|vehicle_leave|increase_occupancy|empty_lot|full_lot|camera_offline|camera_online)$",
    )


class OccupancySliderRequest(BaseModel):
    occupancy_pct: float = Field(..., ge=0.0, le=100.0)


class ZonePayload(BaseModel):
    id: str
    name: str
    zone_type: str = "slot"
    points: List[List[int]]


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "CampusPark AI"}


@app.get("/api/lots")
def get_lots() -> List[dict]:
    return manager.list_lots()


@app.get("/api/lots/{lot_id}")
def get_lot(lot_id: str) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    return manager.get_lot_detail(lot_id)


@app.get("/api/lots/{lot_id}/frame")
def get_lot_frame(lot_id: str, kind: str = "annotated") -> Response:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    data = manager.get_frame_bytes(lot_id, kind=kind)
    if not data:
        raise HTTPException(status_code=404, detail="No frame available in current mode")
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/lots/{lot_id}/reference")
def get_lot_reference(lot_id: str) -> FileResponse:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    ref_path = manager.get_reference_image_path(lot_id)
    if not ref_path or not ref_path.exists():
        raise HTTPException(status_code=404, detail="Reference image not found")
    return FileResponse(path=str(ref_path), media_type="image/png")


@app.post("/api/lots/{lot_id}/mode")
def configure_lot_mode(lot_id: str, req: ModeConfigRequest) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    return manager.configure_lot(
        lot_id,
        mode=req.mode,
        sampling_fps=req.sampling_fps,
        detector_backend=req.detector_backend,
    )


@app.post("/api/lots/{lot_id}/simulate")
def simulate_lot(lot_id: str, req: SimulateRequest) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    return manager.simulate_action(lot_id, req.action)


@app.post("/api/lots/{lot_id}/set-occupancy")
def set_lot_occupancy(lot_id: str, req: OccupancySliderRequest) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    return manager.set_occupancy_pct(lot_id, req.occupancy_pct)


@app.get("/api/dataset/summary")
def get_dataset_summary() -> dict:
    return explorer.summary()


@app.get("/api/dataset/item")
def get_dataset_item(split: str = "test", index: int = 0) -> dict:
    try:
        return explorer.analyze_item(split, index)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/dataset/image")
def get_dataset_image(split: str = "test", index: int = 0, annotated: bool = True) -> Response:
    try:
        data = explorer.render_image(split, index, annotated=annotated)
        return Response(content=data, media_type="image/jpeg")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/dataset/upload-image")
async def upload_dataset_image(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        raise HTTPException(status_code=400, detail="Please upload a JPG, PNG, or WEBP image.")
    raw = await file.read()
    try:
        return explorer.analyze_uploaded_image(raw, file.filename, manager._get_yolo())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/live-clip/video")
def get_live_clip_video() -> FileResponse:
    vid = ROOT / "data" / "live_clip" / "lot.mp4"
    if not vid.exists():
        raise HTTPException(status_code=404, detail="Live clip video not found")
    return FileResponse(path=str(vid), media_type="video/mp4")


@app.get("/api/live-clip/replay")
def get_live_clip_replay() -> dict:
    replay_path = ROOT / "data" / "live_clip" / "replay.json"
    stalls_path = ROOT / "data" / "live_clip" / "stalls.json"
    if not replay_path.exists() or not stalls_path.exists():
        raise HTTPException(status_code=404, detail="Live clip replay data not found")
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    stalls = json.loads(stalls_path.read_text(encoding="utf-8"))
    return {**replay, "frameSize": stalls.get("frameSize", [384, 304]), "stalls": stalls.get("stalls", {})}


@app.put("/api/lots/{lot_id}/zones")
def update_lot_zones(lot_id: str, zones: List[ZonePayload]) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    return manager.update_zones(lot_id, [z.model_dump() for z in zones])


@app.post("/api/lots/{lot_id}/upload-video")
async def upload_lot_video(lot_id: str, file: UploadFile = File(...)) -> dict:
    if lot_id not in manager.lots:
        raise HTTPException(status_code=404, detail="Parking lot not found")
    if not file.filename or not file.filename.lower().endswith((".mp4", ".avi", ".mov")):
        raise HTTPException(status_code=400, detail="Invalid video file. Please upload MP4, AVI, or MOV.")
    uploads_dir = ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / f"{lot_id}_{Path(file.filename).name}"
    dest.write_bytes(await file.read())
    return manager.configure_lot(lot_id, mode="ai_video", video_path=str(dest))


@app.get("/api/recommendations")
def get_recommendations(use_gemini: bool = False) -> dict:
    return manager.get_recommendations(use_gemini=use_gemini)


@app.get("/api/evaluation")
def get_evaluation() -> dict:
    eval_path = ROOT / "data" / "reports" / "evaluation_results.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not generated yet")
    return json.loads(eval_path.read_text(encoding="utf-8"))


@app.websocket("/ws/lots")
async def websocket_lots(websocket: WebSocket, lot_id: str = "lot-a") -> None:
    await websocket.accept()
    try:
        while True:
            target = lot_id if lot_id in manager.lots else "lot-a"
            payload = {
                "lots": manager.list_lots(),
                "selected": manager.get_lot_detail(target),
            }
            await websocket.send_json(payload)
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
