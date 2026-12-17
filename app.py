"""FastAPI web server for the Image Forensic Enhancer application."""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import (
    EnhanceParams,
    crop_resize,
    enhance,
    generate_demo_image,
    render_psf_preview,
    sharpness,
    sweep_motion_grid,
)

# paths and limits for uploaded images kept in memory
APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
MAX_SESSIONS = 12
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


# holds one uploaded image and its most recent enhanced output
class ImageSession:
    def __init__(self, image_id: str, filename: str, original: np.ndarray) -> None:
        self.image_id = image_id
        self.filename = filename
        self.original = original
        self.latest_enhanced: np.ndarray | None = None


# in-memory LRU cache of active image sessions
SESSIONS: OrderedDict[str, ImageSession] = OrderedDict()


# save a new image session and drop the oldest one if we pass the limit
def _store_session(filename: str, img: np.ndarray) -> ImageSession:
    image_id = uuid.uuid4().hex[:12]
    session = ImageSession(image_id=image_id, filename=filename, original=img)
    SESSIONS[image_id] = session
    SESSIONS.move_to_end(image_id)
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return session


# look up a session by id and mark it as recently used
def _get_session(image_id: str) -> ImageSession:
    session = SESSIONS.get(image_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Image session not found. Please upload an image again.")
    SESSIONS.move_to_end(image_id)
    return session


# encode a BGR numpy image as a base64 PNG data URL for the frontend
def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# encode a BGR numpy image as raw PNG bytes for file downloads
def _encode_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return buf.tobytes()


# request body for /api/enhance
class EnhanceRequest(BaseModel):
    image_id: str
    params: dict[str, Any] = Field(default_factory=dict)


# request body for /api/sweep with default motion lengths and angles
class SweepRequest(BaseModel):
    image_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    lengths: list[float] = Field(default_factory=lambda: [7.0, 15.0, 25.0])
    angles: list[float] = Field(default_factory=lambda: [0.0, 45.0, 90.0, 135.0])
    iters: int = Field(default=15, ge=1, le=60)


# set up FastAPI and serve the frontend static files
app = FastAPI(title="Image Forensic Enhancer", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# serve the main page
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# simple health check endpoint
@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "sessions": len(SESSIONS)}


# decode an uploaded image, store it in a session, and return its dimensions + preview
@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")

    # decode raw bytes into an OpenCV BGR image
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode that file as an image.")

    session = _store_session(file.filename or "uploaded.png", img)
    h, w = img.shape[:2]
    return {
        "image_id": session.image_id,
        "filename": session.filename,
        "width": int(w),
        "height": int(h),
        "original_url": _encode_png_b64(img),
    }


# generate the built-in motion-blurred demo plate and return starting params for it
@app.post("/api/demo")
async def load_demo() -> dict[str, Any]:
    img = await asyncio.to_thread(generate_demo_image)
    session = _store_session("demo_motion_plate.png", img)
    h, w = img.shape[:2]
    return {
        "image_id": session.image_id,
        "filename": session.filename,
        "width": int(w),
        "height": int(h),
        "original_url": _encode_png_b64(img),
        "recommended_params": {
            "xr": [28, 72],
            "yr": [38, 72],
            "upscale": 2,
            "denoise": 3.0,
            "auto_gamma": True,
            "gamma": 1.0,
            "brightness": 0,
            "contrast": 1.05,
            "clahe": 2.0,
            "deblur": "Richardson-Lucy",
            "blur_type": "Motion",
            "blur_size": 11.0,
            "angle": 12.0,
            "iters": 18,
            "balance": 0.05,
            "sharpen": 0.5,
            "radius": 1.5,
        },
    }


# run the enhancement pipeline and return baseline, enhanced result, PSF preview, and sharpness stats
@app.post("/api/enhance")
async def run_enhance(req: EnhanceRequest) -> dict[str, Any]:
    session = _get_session(req.image_id)
    p = EnhanceParams.from_dict(req.params).to_dict()

    def _process() -> dict[str, Any]:
        t0 = time.perf_counter()
        # plain crop + bicubic upscale for before/after comparison
        baseline = crop_resize(session.original, p, cv2.INTER_CUBIC)
        enhanced = enhance(session.original, p)
        psf_img = render_psf_preview(p, size=96)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # keep latest result in the session so /api/download can export it
        session.latest_enhanced = enhanced
        base_sharp = sharpness(baseline)
        enh_sharp = sharpness(enhanced)
        eh, ew = enhanced.shape[:2]

        return {
            "params": p,
            "baseline_url": _encode_png_b64(baseline),
            "enhanced_url": _encode_png_b64(enhanced),
            "psf_url": _encode_png_b64(psf_img),
            "baseline_sharpness": round(base_sharp, 1),
            "enhanced_sharpness": round(enh_sharp, 1),
            "output_width": int(ew),
            "output_height": int(eh),
            "elapsed_ms": round(elapsed_ms, 1),
        }

    # run heavy OpenCV/skimage work off the main async event loop
    return await asyncio.to_thread(_process)


# test a grid of motion blur lengths and angles so the user can pick the clearest one
@app.post("/api/sweep")
async def run_sweep(req: SweepRequest) -> dict[str, Any]:
    session = _get_session(req.image_id)
    p = EnhanceParams.from_dict(req.params).to_dict()
    # cap list sizes and clamp values to keep sweep times reasonable
    lengths = [float(np.clip(x, 1.0, 60.0)) for x in req.lengths[:5]] or [7.0, 15.0, 25.0]
    angles = [float(np.clip(x, 0.0, 180.0)) for x in req.angles[:6]] or [0.0, 45.0, 90.0, 135.0]

    def _process() -> dict[str, Any]:
        t0 = time.perf_counter()
        items = sweep_motion_grid(
            session.original, p, lengths=lengths, angles=angles, iters=req.iters
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tiles = [
            {
                "angle": item["angle"],
                "length": item["length"],
                "sharpness": round(item["sharpness"], 1),
                "image_url": _encode_png_b64(item["image"]),
            }
            for item in items
        ]
        return {
            "lengths": lengths,
            "angles": angles,
            "iters": req.iters,
            "elapsed_ms": round(elapsed_ms, 1),
            "tiles": tiles,
        }

    return await asyncio.to_thread(_process)


# send the latest enhanced image back as a downloadable PNG file
@app.get("/api/download/{image_id}")
async def download_result(image_id: str) -> Response:
    session = _get_session(image_id)
    if session.latest_enhanced is None:
        raise HTTPException(status_code=400, detail="Run Enhance first before downloading.")
    png_bytes = await asyncio.to_thread(_encode_png_bytes, session.latest_enhanced)
    stem = Path(session.filename).stem
    filename = f"{stem}_enhanced.png"
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
