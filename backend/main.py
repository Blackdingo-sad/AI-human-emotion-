from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import os, cv2, base64, numpy as np, random
from .dnn.dnn_face import load_dnn, detect_faces
from .model_infer import classify_face
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
frontend_dir = BASE_DIR / "frontend"
prototxt = BASE_DIR / "backend/models/deploy.prototxt"
caffemodel = BASE_DIR / "backend/models/res10_300x300_ssd_iter_140000.caffemodel"

app = FastAPI()
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_index():
    with open(BASE_DIR / "frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

# Load model
net = load_dnn(prototxt, caffemodel)

@app.post("/predict")
async def predict(image_data: str = Form(...)):
    """Nhận frame dạng base64, detect faces và trả kết quả"""
    try:
        header, data = image_data.split(",", 1)
        img_bytes = base64.b64decode(data)

        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return JSONResponse({"error": "Không thể đọc ảnh từ dữ liệu base64"}, status_code=400)

        boxes = detect_faces(frame, net, conf_thr=0.5)
        conf = 0
        emotion = "Không phát hiện khuôn mặt"

        if boxes:
            (x1, y1, x2, y2, conf) = boxes[0]
            y1, x1 = max(0, y1), max(0, x1)
            y2, x2 = min(frame.shape[0], y2), min(frame.shape[1], x2)
            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size > 0:
                res = classify_face(face_crop)
                emotion = res["label"]
                score = res["score"]

        return JSONResponse({
            "score": f"{score:.2f}",
            "emotion": emotion
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
