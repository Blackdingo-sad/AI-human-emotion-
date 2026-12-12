from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .dnn.dnn_face import detect_faces, load_dnn
from .model_infer import classify_face


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
PROTOTXT = BASE_DIR / "backend" / "models" / "deploy.prototxt"
CAFFEMODEL = BASE_DIR / "backend" / "models" / "res10_300x300_ssd_iter_140000.caffemodel"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

app = FastAPI()
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
face_detector = load_dnn(PROTOTXT, CAFFEMODEL)


@app.get("/", response_class=HTMLResponse)
def serve_index():
    return (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    """Receive one uploaded image and classify the first detected face."""
    try:
        suffix = Path(image.filename or "").suffix.lower()
        expected_type = ALLOWED_IMAGE_TYPES.get(suffix)
        if expected_type is None or image.content_type != expected_type:
            return JSONResponse(
                {"error": "Unsupported image type. Upload a JPG, PNG, or WebP image."},
                status_code=415,
            )

        image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            return JSONResponse({"error": "Image exceeds the 10 MB limit."}, status_code=413)
        if not image_bytes:
            return JSONResponse({"error": "Uploaded image is empty."}, status_code=400)

        frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return JSONResponse({"error": "Could not decode image data"}, status_code=400)

        boxes = detect_faces(frame, face_detector, conf_thr=0.5)
        if not boxes:
            return JSONResponse({"face_detected": False, "emotion": None, "score": None, "bbox": None})

        x1, y1, x2, y2, _ = boxes[0]
        height, width = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return JSONResponse({"face_detected": False, "emotion": None, "score": None, "bbox": None})

        result = classify_face(face_crop)
        return JSONResponse({
            "face_detected": True,
            "emotion": result["label"],
            "score": result["score"],
            "bbox": [x1, y1, x2, y2],
        })
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
