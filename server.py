"""
FastAPI backend — Face Recognition Dashboard
"""

import asyncio
import json
import time

import cv2
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.camera import SharedCamera
from src.face_db import FaceDatabase
from src.log_manager import LogManager
from src.recognizer import FaceRecognizer, _analyzer_ready, detect_all, preload
from src.trainer import auto_train_stream

# ── Shared state ─────────────────────────────────────────────────────────────
camera    = SharedCamera(0)
face_db   = FaceDatabase()
log_mgr   = LogManager()
_recognizer: FaceRecognizer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _recognizer
    preload()              # start model download in background thread
    camera.start()
    _recognizer = FaceRecognizer(face_db)
    _recognizer.start(camera.get_frame)
    yield
    _recognizer.stop()
    camera.stop()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Pages ─────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse("static/index.html")


# ── Status ────────────────────────────────────────────────────────────────────
@app.get("/api/status")
async def status():
    return {
        "model_ready":   _analyzer_ready.is_set(),
        "people_count":  face_db.count(),
        "log_count":     len(log_mgr.get_log()),
    }


# ── MJPEG video stream ────────────────────────────────────────────────────────
async def _frame_generator():
    while True:
        frame = camera.get_frame()
        if frame is not None:
            results = _recognizer.get_results() if _recognizer else []
            out     = _draw_recognitions(frame, results)

            # Persist recognized names to log
            for name, conf, _ in results:
                if name != "לא ידוע" and conf >= 0.5:
                    log_mgr.add_entry(name, conf)

            _, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 83])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
        await asyncio.sleep(0.033)   # ~30 fps


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace;boundary=frame",
    )


# ── Auto-training (SSE stream) ────────────────────────────────────────────────
@app.get("/api/train")
async def train(name: str, query: str = ""):
    async def _stream():
        async for event in auto_train_stream(name, query or name, face_db):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Identify uploaded image ───────────────────────────────────────────────────
@app.post("/api/identify")
async def identify(file: UploadFile = File(...)):
    data = await file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"faces": []}

    results = []
    for emb, loc, _score in detect_all(img):
        name, conf = face_db.identify(emb)
        results.append({
            "name":       name,
            "confidence": round(float(conf), 3),
        })
    return {"faces": results}


# ── Mobile frame (phone camera → server) ─────────────────────────────────────
@app.post("/api/mobile_frame")
async def mobile_frame(file: UploadFile = File(...)):
    data = await file.read()
    arr  = np.frombuffer(data, np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"faces": []}

    results = []
    for emb, loc, _score in detect_all(img):
        name, conf = face_db.identify(emb)
        if name != "לא ידוע" and conf >= 0.5:
            log_mgr.add_entry(name, conf)
        results.append({
            "name":       name,
            "confidence": round(float(conf), 3),
            "bbox":       list(loc),
        })
    return {"faces": results}


# ── People (known faces) ──────────────────────────────────────────────────────
@app.get("/api/people")
async def get_people():
    return {"people": face_db.get_names()}


@app.delete("/api/people/{name}")
async def delete_person(name: str):
    face_db.remove_face(name)
    return {"ok": True}


# ── Log (who passed by) ───────────────────────────────────────────────────────
@app.get("/api/log")
async def get_log():
    return {"log": log_mgr.get_log(), "unique": log_mgr.total_unique()}


@app.post("/api/log/clear")
async def clear_log():
    log_mgr.clear()
    return {"ok": True}


# ── SSE — push live log updates every second ──────────────────────────────────
@app.get("/api/events")
async def events():
    async def _stream():
        last_count = -1
        while True:
            log   = log_mgr.get_log()
            count = len(log)
            if count != last_count:
                last_count = count
                payload = {
                    "log":    log[-20:],
                    "unique": log_mgr.total_unique(),
                    "total":  count,
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.8)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# ── Helper: draw detection boxes ─────────────────────────────────────────────
def _draw_recognitions(frame: np.ndarray, results) -> np.ndarray:
    out = frame.copy()
    for name, conf, (top, right, bottom, left) in results:
        known = name != "לא ידוע"
        color = (60, 220, 100) if known else (60, 80, 245)

        cv2.rectangle(out, (left, top), (right, bottom), color, 2)

        label = f"{name}  {conf:.0%}" if known else "Unknown"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 1)
        cv2.rectangle(out, (left, top - th - 12), (left + tw + 8, top), color, -1)
        cv2.putText(out, label, (left + 4, top - 4),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (10, 10, 10), 1)
    return out
