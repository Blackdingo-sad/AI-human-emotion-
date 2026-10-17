# Nhận diện cảm xúc khuôn mặt

Ứng dụng demo nhận một ảnh, tìm khuôn mặt và dự đoán một trong năm nhãn: **Angry, Fear, Happy, Sad, Suprise**. Demo hiện hỗ trợ ảnh JPG/JPEG, PNG và WebP, tối đa 10 MB. Mỗi ảnh được phân tích khuôn mặt đầu tiên mà bộ phát hiện tìm thấy.

## Quy trình AI

1. **Face Detection:** OpenCV DNN (Res10 SSD) tìm vị trí khuôn mặt trong ảnh.
2. **Crop Face:** Cắt vùng khuôn mặt theo bounding box đã phát hiện và giới hạn tọa độ trong khung ảnh.
3. **Preprocessing:** Chuyển BGR sang RGB, resize về 100×100, đổi pixel về `[0, 1]` và chuẩn hóa bằng ImageNet mean `[0.485, 0.456, 0.406]` cùng std `[0.229, 0.224, 0.225]`.
4. **EfficientNet:** EfficientNet-B0 nhận ảnh đã xử lý và tạo điểm số cho năm lớp.
5. **Prediction:** Ứng dụng chọn lớp có xác suất cao nhất và hiển thị nhãn cùng confidence. Nếu không tìm thấy mặt, demo báo rõ và không chạy phân loại.

## Chạy demo

Cài dependencies trong môi trường Python của dự án, sau đó cấu hình checkpoint cảm xúc theo hướng dẫn tại [backend/README.txt](backend/README.txt). Khởi động API:

```powershell
uvicorn backend.main:app --port 8000
```

Mở `http://localhost:8000`, chọn ảnh và bấm **Phân tích ảnh**. Giao diện hiển thị ảnh xem trước, trạng thái xử lý/lỗi, nhãn dự đoán và confidence.

## Dataset và huấn luyện

- `EDA.ipynb`: quét `Data/`, dùng face detector để phân loại ảnh và sao chép ảnh sang `Clean_Data/` hoặc `_no_face/`; ảnh gốc được giữ nguyên.
- `Model_Building.ipynb`: cấu hình huấn luyện EfficientNet-B0 và đánh giá trên validation.
- `backend/`: FastAPI, face detector và classifier phục vụ demo.
- `frontend/index.html`: giao diện upload ảnh.

Chi tiết cấu hình checkpoint cục bộ hoặc Hugging Face Hub nằm trong [backend/README.txt](backend/README.txt). Checkpoint classifier không được kèm trong repository hiện tại.
