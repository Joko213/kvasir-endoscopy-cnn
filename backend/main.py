import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from utils import (
    CLASS_NAMES,
    INPUT_SIZE,
    RESIZE_MODE,
    init_model_bundle,
    load_ood_artifact,
    predict_image,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model_kvasir.keras"
OOD_PATH = BASE_DIR / "models" / "ood_detector.npz"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".jfif"}

# Pisahkan beberapa origin dengan koma, misal:
# ALLOWED_ORIGINS="https://joko213-kvasir-endoscopy-classifier.static.hf.space,http://127.0.0.1:5500"
RAW_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS = (
    ["*"]
    if RAW_ORIGINS == "*"
    else [o.strip().rstrip("/") for o in RAW_ORIGINS.split(",") if o.strip()]
)

model = None
ood_artifact = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, ood_artifact
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")

    print("Memuat model...")
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    init_model_bundle(model)
    print(f"Model & bundle cache berhasil dimuat (RESIZE_MODE={RESIZE_MODE}).")

    if OOD_PATH.exists():
        ood_artifact = load_ood_artifact(str(OOD_PATH))
        print(
            "OOD artifact aktif: "
            f"T={ood_artifact.temperature:.4f}, "
            f"knn_thr={ood_artifact.knn_threshold}, "
            f"energy_thr={ood_artifact.energy_threshold}, "
            f"mahal_thr={ood_artifact.mahal_threshold}, "
            f"conf_thr={ood_artifact.confidence_threshold}, "
            f"ent_thr={ood_artifact.entropy_threshold}"
        )
    else:
        ood_artifact = None
        print(
            f"PERINGATAN: {OOD_PATH} tidak ditemukan! "
            "Backend berjalan dalam mode fallback (tanpa k-NN/Energy)."
        )

    # Warm-up inference + jalur embedding/OOD agar request pertama tidak lambat.
    # Catatan: jika RAM container sangat mepet saat startup, blok predict_image ini bisa dinonaktifkan sementara.
    dummy_arr = np.zeros((1, INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
    _ = model(dummy_arr, training=False)
    warmup_rgb = np.random.default_rng(0).integers(
        0, 255, (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8
    )
    _ = predict_image(
        model,
        Image.fromarray(warmup_rgb),
        include_gradcam=False,
        ood_artifact=ood_artifact,
    )
    print("Warm-up selesai. Backend siap menerima request.")

    yield

    model = None
    ood_artifact = None


app = FastAPI(
    title="Kvasir-v2 Endoscopy Classifier API",
    description=(
        "API klasifikasi citra endoskopi (esophagitis, normal-cecum, "
        "ulcerative-colitis) dengan Reject Option (k-NN + Energy OOD) dan Grad-CAM."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Kvasir-v2 Endoscopy Classifier API aktif.",
        "classes": CLASS_NAMES,
        "ood_loaded": ood_artifact is not None,
        "endpoints": {"predict": "/predict", "health": "/health"},
    }


@app.get("/health")
def health():
    ood_info = None
    if ood_artifact is not None:
        ood_info = {
            "temperature": float(ood_artifact.temperature),
            "knn_threshold": ood_artifact.knn_threshold,
            "energy_threshold": ood_artifact.energy_threshold,
            "mahal_threshold": ood_artifact.mahal_threshold,
            "confidence_threshold": ood_artifact.confidence_threshold,
            "entropy_threshold": ood_artifact.entropy_threshold,
        }
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "ood_loaded": ood_artifact is not None,
        "resize_mode": RESIZE_MODE,
        "classes": CLASS_NAMES,
        "ood_config": ood_info,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.65),
    entropy_threshold: float = Form(0.70),
):
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum siap.")

    ext = Path(file.filename or "").suffix.lower()
    is_image_mime = bool(file.content_type and file.content_type.startswith("image/"))
    if not (is_image_mime or ext in ALLOWED_EXTS):
        raise HTTPException(
            status_code=415,
            detail="File harus berupa gambar (JPEG/PNG/WebP/JFIF).",
        )

    # Baca maksimal batas + 1 byte agar file raksasa tidak membebani RAM server
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="File gambar kosong.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Ukuran file terlalu besar (maksimal 10 MB).",
        )

    try:
        # JANGAN panggil .convert("RGB") di sini agar transparansi RGBA/LA/P
        # dan orientasi EXIF tetap ditangani bersih oleh utils.py
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak valid atau rusak.",
        )

    result = await run_in_threadpool(
        predict_image,
        model,
        image,
        confidence_threshold=confidence_threshold,
        entropy_threshold=entropy_threshold,
        include_gradcam=True,
        ood_artifact=ood_artifact,
    )

    return result


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)