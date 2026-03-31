import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import random
import numpy as np
from torchvision import models
from pathlib import Path
import timm

BASE_DIR = Path(__file__).resolve().parent.parent
best_b0_pt = BASE_DIR / "backend/models/model_b2.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


labels = ['Angry', 'Fear', 'Happy', 'Sad', 'Suprise']

# device = "cuda" if torch.cuda.is_available() else "cpu"
# model_b0 = models.efficientnet_b0(pretrained=False)
# model_b0.classifier[1] = torch.nn.Linear(model_b0.classifier[1].in_features, len(labels))

# state_dict = torch.load(best_b0_pt, map_location=device)
# model_b0.load_state_dict(state_dict)
# model_b0.to(device)
# model_b0.eval()

# --- Load model an toàn ---
try:
    # Trường hợp: bạn đã lưu toàn bộ model
    model_b0 = torch.load(best_b0_pt, map_location=device,weights_only=False)
    print("✅ Loaded full model directly from .pt")
except Exception as e:
    print("⚠️ Loading full model failed, fallback to state_dict:", e)
    # Nếu là state_dict thì khởi tạo lại EfficientNet
    model_b0 = timm.create_model('efficientnet_b0', pretrained=False, num_classes=len(labels))
    state_dict = torch.load(best_b0_pt, map_location=device,weights_only=False)
    model_b0.load_state_dict(state_dict)

model_b0.to(device)
model_b0.eval()


def preprocess_face(face_img):
    """Chuẩn hóa ảnh trước khi đưa vào model"""
    img = cv2.resize(face_img, (260, 260))  # Hoặc kích thước bạn đã dùng khi train
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5  # Normalize [-1,1], nếu bạn dùng cách khác khi train thì nói mình chỉnh lại
    img = np.transpose(img, (2, 0, 1))  # (C,H,W)
    tensor = torch.tensor(img).unsqueeze(0).to(device)
    return tensor

def classify_face(face_img, model_type="B0"):
    """Phân loại cảm xúc khuôn mặt"""
    try:
        tensor = preprocess_face(face_img)
        with torch.no_grad():
            output = model_b0(tensor)
            probs = F.softmax(output, dim=1)
            score, idx = torch.max(probs, dim=1)
            label = labels[idx.item()]
            return {"label": label, "score": float(score.item())}
    except Exception as e:
        return {"label": f"error e = {e}", "score": 0.0, "error": str(e)}


# def classify_face(face_img):
#     label = random.choice(labels)
#     score = round(random.uniform(0.7, 0.99), 2)
#     return {"label": label, "score": score}
