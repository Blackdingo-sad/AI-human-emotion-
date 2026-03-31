# Nhận Diện Cảm Xúc Khuôn Mặt (FER) – README Dự Án

## 0) Mục tiêu & Phạm vi
- **Bài toán:** Phân loại cảm xúc khuôn mặt từ ảnh với 5 lớp: **Angry, Fear, Happy, Sad, Suprise**.
- **Chuỗi xử lý tổng thể:**  
  `Raw Data → EDA (lọc mặt) → Clean_Data → Train (EfficientNet-B0) → Evaluation → Serving API 
- **Thước đo chính:** **Macro-F1** trên **validation/test** (phù hợp dữ liệu lệch lớp).  
- **Seed:** 42.  
- **Chuẩn hoá:** theo ImageNet (mean/std).

---

## 1) Đặc tả tiền xử lý (Preprocessing Spec)
- **Detector khuôn mặt:** OpenCV DNN (Res10 SSD + Caffe).  
  - Ngưỡng confidence mặc định: `0.30` (điều chỉnh trong EDA khi cần).
- **Xử lý ảnh:**
  - Crop theo bbox + **margin 10–20%** (giữ trán/cằm); (tuỳ chọn) **align** theo 2 mắt.
  - Resize:
    - **EfficientNet-B0:** `224×224`
    - Normalize theo **ImageNet**: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- **Augmentation (vừa phải):** lật ngang (p=0.5), xoay ±10–15°, tăng/giảm sáng & tương phản ±10%, RandomErasing nhỏ.
- **Mất cân bằng lớp:** dùng **class weights** (hoặc balanced sampler).

---

## 2) EDA & Làm sạch dữ liệu 
**Mục tiêu:** giữ nguyên dữ liệu gốc; chỉ **copy** để kiểm tra & huấn luyện.

1. **EDA.ipynb**:
   - Quét toàn bộ `Data/`.
   - Ảnh **đọc lỗi** → copy vào `_no_face/<class>/BROKEN__*.jpg`.
   - Ảnh **không có mặt** → copy vào `_no_face/<class>/NOFACE__*.jpg`.
   - Ảnh **có ≥ 1 mặt** → copy vào `Clean_Data/<class>/*.jpg`.
   - Sinh báo cáo:
     - `no_face_report.csv` (BROKEN/NOFACE)
     - `clean_data_report.csv` (CLEAN + số mặt tìm thấy)
2. **Tinh chỉnh nhanh:**  
   - Bỏ sót mặt nghiêng → giảm `CONF_THR` (0.25 → 0.20).  
   - Lọt ảnh không mặt → tăng `CONF_THR` (0.35 → 0.5).
3. **Kỳ vọng:** ≥95% ảnh hợp lệ nằm trong `Clean_Data/`.

> Ghi chú: `dnn_face.py` cung cấp `load_dnn()` và `detect_faces()` để tái sử dụng trong notebook.

---

## 3) Chia tập & Tái lập
- Tạo và **đóng băng** `splits/ids_train_val_test.json`.  
- Nếu có nhiều ảnh của 1 người: ưu tiên **identity-wise split** để tránh rò rỉ.

---

## 4) Huấn luyện 
Huấn luyện **B0 baseline**.

### 4.1 EfficientNet-B0 (baseline)
- **Backbone:** EfficientNet-B0 (pretrained ImageNet)  
- **Input:** 224×224  
- **Optimizer:** Adam (LR=1e-3, weight_decay=1e-4)  
- **Freeze plan:** đóng băng stem + 1–2 stage đầu (3–5 epoch) → unfreeze toàn bộ  
- **Regularization:** dropout 0.2 (head), label smoothing 0.05  
- **Scheduler:** cosine + warmup 1–2 epoch  
- **Batch/Epochs:** 32 / 25 (early stopping **patience=5** theo **macro-F1(val)**)  
- **Artifacts:** `checkpoints/best_b0.pth|h5`, `reports/train_results.md`


**Thứ tự nhãn (cố định trong toàn bộ script/model):**  
`[Angry, Fear, Happy, Sad, Suprise]`

---

## 5) Đánh giá mô hình (Model Evaluation)
- **Chính:** **Macro-F1** (val/test)  
- **Phụ:** Accuracy, per-class Precision/Recall/F1, **Confusion Matrix**  
- **Stress tests:** góc nghiêng (±15°/±30°), thay đổi ánh sáng, che khuất nhỏ  
- **Hiệu năng:** độ trễ (ms/ảnh), bộ nhớ (B0 vs B2)  
- **Đầu ra:**  
  - `eval/metrics.json`, `eval/confusion_matrix.png`  
  - `eval/eval_report.md` (tóm tắt + phân tích lỗi)

---

## 6) Phục vụ & Demo
- **API (serve):** FastAPI/Flask `/predict`
  - Input: ảnh (multipart/form-data)
  - Các bước: detect → crop/align → resize/normalize → model
  - Output: `{ label, score, bbox }`
- **UI (demo_app):** upload ảnh → vẽ bbox + hiển thị nhãn & xác suất  
  - (Tuỳ chọn) Trang so sánh B0 vs B2.

---

## 7) Lộ trình đề xuất (5–7 ngày)
- **D1–D2:** EDA/clean hoàn tất; train B0 baseline → macro-F1(val).  
- **D3–D4:** Train B2 + chọn mô hình tốt nhất; Evaluation + API.  
- **D5:** UI demo + slides + README hoàn thiện.  
- **D6–D7:** Kiểm tra tái lập, diễn tập demo.

---

## 8) Tiêu chí chấp nhận
- **Macro-F1(test)** ≥ _mục tiêu (ví dụ 0.78)_  
- Không có lớp nào **F1 < 0.60**  
- **Latency**: <300ms mỗi ảnh 224×224 (không tính detector quá nặng)  
- Tái lập được với **seed=42**


