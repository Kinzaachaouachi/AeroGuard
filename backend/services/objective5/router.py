from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .schemas import AnalysisResponse, Objective5Status
from .service import (
    Objective5InputError,
    Objective5Service,
    Objective5Unavailable,
    get_objective5_service,
)


router = APIRouter(prefix="/api/objective5", tags=["objective5"])
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_SENSOR_BYTES = 10 * 1024 * 1024
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SENSOR_SUFFIXES = {".csv", ".txt"}


def _service(request: Request) -> Objective5Service:
    return getattr(request.app.state, "objective5_service", None) or get_objective5_service()


async def _read_limited(upload: UploadFile, limit: int, kind: str) -> bytes:
    content = await upload.read(limit + 1)
    await upload.close()
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"{kind} upload exceeds the {limit // (1024 * 1024)} MB limit.")
    if not content:
        raise HTTPException(status_code=422, detail=f"The uploaded {kind.lower()} is empty.")
    return content


def _validate_image(content: bytes) -> None:
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 30_000_000:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the 30 megapixel limit.")
            image.verify()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail="The uploaded file is not a valid supported image.") from exc


@router.get("/status", response_model=Objective5Status)
def objective5_status(request: Request) -> dict:
    return _service(request).status()


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(
    request: Request,
    image: UploadFile | None = File(default=None),
    sensor_csv: UploadFile | None = File(default=None),
    sensor_text: str | None = Form(default=None),
) -> dict:
    if sensor_csv is not None and sensor_text and sensor_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Provide sensor readings as a file or pasted text, not both.",
        )

    image_content = None
    if image is not None:
        if Path(image.filename or "").suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, WEBP, BMP, TIF, or TIFF image.")
        image_content = await _read_limited(image, MAX_IMAGE_BYTES, "Image")
        _validate_image(image_content)

    sensor_content = None
    if sensor_csv is not None:
        if Path(sensor_csv.filename or "").suffix.lower() not in SENSOR_SUFFIXES:
            raise HTTPException(status_code=415, detail="Upload sensor readings as a CSV or TXT file.")
        sensor_bytes = await _read_limited(sensor_csv, MAX_SENSOR_BYTES, "Sensor CSV")
        try:
            sensor_content = sensor_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="The sensor CSV must be UTF-8 encoded.") from exc
    elif sensor_text is not None and sensor_text.strip():
        if len(sensor_text.encode("utf-8")) > MAX_SENSOR_BYTES:
            raise HTTPException(status_code=413, detail="Pasted sensor data exceeds the 10 MB limit.")
        sensor_content = sensor_text

    if image_content is None and sensor_content is None:
        raise HTTPException(status_code=422, detail="Provide an inspection image, sensor CSV, or both.")

    try:
        return await run_in_threadpool(
            _service(request).analyze,
            image_content,
            sensor_content,
        )
    except Objective5InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Objective5Unavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
