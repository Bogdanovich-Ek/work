"""Great Decision — FastAPI-бэкенд для решающей модели (жанры фильма по постеру и описанию)."""
from __future__ import annotations

import base64
import io
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from model import Engine, WORK, decode_image

APP_DIR = Path(__file__).resolve().parent
DATA_GLOB = sorted((WORK / "datamm").glob("*.parquet"))

app = FastAPI(title="Great Decision API")
engine = Engine()

# для /api/sample: читаем один row-group на запрос, чтобы не держать датасет в RAM
_samples = pq.ParquetFile(DATA_GLOB[0])


@app.get("/")
def index():
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "TwoStreamFusion (CA-fusion)",
            "genres": engine.genres, "device": engine.device,
            "device_events": engine.events()}


@app.post("/api/predict")
async def predict(image: UploadFile | None = File(None), text: str = Form("")):
    if image is None or not image.filename:
        pil_image = None
    else:
        try:
            pil_image = decode_image(await image.read())
        except Exception:
            raise HTTPException(400, "не удалось прочитать изображение")

    try:
        t0 = time.perf_counter()
        result = engine.predict(pil_image, text)
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return result


@app.get("/api/sample")
def sample():
    """Случайный фильм из датасета MM-IMDb: постер + описание + истинные жанры."""
    group = random.randrange(_samples.num_row_groups)
    tbl = _samples.read_row_group(group).select(["image", "text", "labels"])
    i = random.randrange(tbl.num_rows)
    raw = tbl.column("image")[i].as_py()
    img_bytes = raw["bytes"] if isinstance(raw, dict) else raw
    labels = tbl.column("labels")[i].as_py()
    return {
        "image_b64": base64.b64encode(img_bytes).decode(),
        "text": tbl.column("text")[i].as_py(),
        "true_labels": [str(x) for x in (labels.tolist() if hasattr(labels, "tolist") else labels)],
    }
