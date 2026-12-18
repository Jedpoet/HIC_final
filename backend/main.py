"""FastAPI backend for the MediaPipe Gaze-Tracked PDF Reader."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .gaze_tracker import GazeTracker

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
CALIBRATION_PATH = ROOT_DIR / "calibration_data.json"
MODEL_PATH = MODELS_DIR / "face_landmarker.task"

tracker = GazeTracker(
    model_path=MODEL_PATH,
    calibration_path=CALIBRATION_PATH,
    camera_index=0,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Auto-start tracker on server startup
    tracker.start()
    try:
        yield
    finally:
        tracker.stop()


app = FastAPI(
    title="Gaze-Tracked PDF Reader",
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


class CalibrationSampleRequest(BaseModel):
    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class SmoothingRequest(BaseModel):
    min_cutoff: float = Field(..., ge=0.05, le=5.0)
    beta: float = Field(..., ge=0.0, le=1.0)


class DwellRequest(BaseModel):
    dwell_ms: int = Field(..., ge=100, le=5000)


class CameraStartRequest(BaseModel):
    camera_index: int = Field(0, ge=0, le=10)


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    state = tracker.get_state()
    return {
        "running": tracker.is_running(),
        "camera_running": state.camera_running,
        "camera_error": state.camera_error,
        "camera_index": tracker.camera_index,
        "face_detected": state.face_detected,
        "calibrated": state.calibrated,
        "calibration_rmse": state.calibration_rmse,
        "fps": round(state.fps, 1),
    }


@app.get("/api/last-gaze")
async def get_last_gaze() -> dict[str, Any]:
    """回傳凝視滿設定時間所記錄的最後凝視座標（螢幕正規化 x, y，範圍 0~1）。"""
    return tracker.get_last_gaze()


@app.get("/api/tracker/dwell")
async def get_dwell() -> dict[str, Any]:
    """取得目前凝視記錄所需的停留時間（毫秒）。"""
    return {"dwell_ms": tracker.get_gaze_dwell()}


@app.post("/api/tracker/dwell")
async def update_dwell(req: DwellRequest) -> dict[str, Any]:
    """設定凝視多久才記錄座標（100~5000 毫秒）。"""
    value = tracker.set_gaze_dwell(req.dwell_ms)
    return {"ok": True, "dwell_ms": value}


@app.post("/api/tracker/start")
async def start_tracker(req: Optional[CameraStartRequest] = None) -> dict[str, Any]:
    cam_idx = req.camera_index if req is not None else tracker.camera_index
    if tracker.is_running() and cam_idx != tracker.camera_index:
        tracker.stop()
    tracker.start(camera_index=cam_idx)
    return {"ok": True, "camera_index": cam_idx}


@app.post("/api/tracker/stop")
async def stop_tracker() -> dict[str, Any]:
    tracker.stop()
    return {"ok": True}


@app.post("/api/tracker/smoothing")
async def update_smoothing(req: SmoothingRequest) -> dict[str, Any]:
    tracker.set_smoothing(req.min_cutoff, req.beta)
    return {"ok": True, "min_cutoff": req.min_cutoff, "beta": req.beta}


@app.post("/api/calibration/start")
async def start_calibration() -> dict[str, Any]:
    tracker.calibrator.clear_samples()
    return {"ok": True}


@app.post("/api/calibration/sample")
async def add_calibration_sample(req: CalibrationSampleRequest) -> dict[str, Any]:
    return tracker.collect_calibration_sample(req.x, req.y)


@app.post("/api/calibration/fit")
async def fit_calibration() -> dict[str, Any]:
    try:
        return tracker.fit_calibration()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/calibration/reset")
async def reset_calibration() -> dict[str, Any]:
    tracker.reset_calibration()
    return {"ok": True}


@app.get("/api/camera/preview")
async def camera_preview() -> StreamingResponse:
    """MJPEG stream of annotated webcam preview (eye contours + iris markers)."""

    async def frame_generator():
        while True:
            jpeg = tracker.get_latest_jpeg()
            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            await asyncio.sleep(0.05)  # ~20 FPS preview

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/sample-pdf")
async def get_sample_pdf():
    sample_path = ASSETS_DIR / "sample.pdf"
    if not sample_path.exists():
        return JSONResponse(
            status_code=404,
            content={"detail": "Sample PDF not found."},
        )
    return FileResponse(sample_path, media_type="application/pdf", filename="sample.pdf")


@app.websocket("/ws/gaze")
async def gaze_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            state = tracker.get_state()
            await websocket.send_json(state.to_ws_dict())
            await asyncio.sleep(1.0 / 30.0)  # 30 Hz stream
    except WebSocketDisconnect:
        return
    except Exception:
        return


# Serve frontend static files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)
