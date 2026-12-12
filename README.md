# Nhận diện cảm xúc khuôn mặt

Dự án demo nhận một ảnh, phát hiện khuôn mặt và phân loại biểu cảm thành một trong năm lớp: **Angry, Fear, Happy, Sad, Suprise**. Backend dùng FastAPI, OpenCV DNN (Res10 SSD) để tìm khuôn mặt và EfficientNet-B0 để phân loại cảm xúc.

## Kết quả chính (tóm tắt)

| Hạng mục | Kết quả |
| --- | --- |
| Accuracy (11.762 ảnh validation) | **93,54%** |
| Macro precision / recall / F1 | **93,17% / 92,88% / 92,99%** |
| Weighted F1 | **93,52%** |
| Kích thước model | 4,01 M tham số, 16,1 MB FP32 |
| Latency API (CPU, 1 ảnh/request) | ~64 ms/ảnh (phát hiện mặt 29,3 ms + phân loại 34,0 ms) |
| Baseline HOG + nearest centroid | 37,83% accuracy, 26,39% macro F1 |

Chi tiết từng lớp, confusion matrix và cách tái lập nằm ở mục [Đánh giá model](#đánh-giá-model-accuracy-precision-recall-và-f1).

## Trạng thái hiện tại

- Dataset và checkpoint đã được đưa vào workspace cục bộ để chạy thử. Các file lớn này được `.gitignore` loại khỏi Git.
- Checkpoint hiện có là `backend/models/best_b0.pt`, định dạng checkpoint dictionary chứa `state_dict` và metadata như nhãn, kích thước ảnh, normalization, epoch và validation F1.
- `Model_Building.ipynb` hiện có cấu hình dữ liệu, khởi tạo model và cell đánh giá checkpoint; notebook **chưa có vòng lặp huấn luyện hay đoạn lưu checkpoint**. Vì vậy có thể dùng checkpoint hiện có để chạy demo, nhưng muốn train lại cần bổ sung phần training loop.
- Nhãn `Suprise` được giữ nguyên theo tên lớp và thứ tự của checkpoint/notebook.

## Hướng dẫn chạy dự án (quick start)

Làm theo thứ tự sau tại thư mục gốc dự án. Bước 1–2 chỉ cần làm một lần cho mỗi máy.

**1. Kiểm tra yêu cầu**

- Python 3.12. Dependencies (`torch`, `timm`, `opencv-python`…) chiếm khoảng 2,5 GB dung lượng đĩa.
- Checkpoint `backend/models/best_b0.pt` (16,3 MB). File `.pt` bị `.gitignore` loại bỏ nên một bản clone mới **không có** checkpoint; xem bước 3.
- GPU là tùy chọn. Trên CPU thuần, mỗi ảnh qua API tốn khoảng 60–70 ms (xem mục benchmark).

**2. Tạo môi trường và cài dependencies**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu máy không có `py` launcher, thay dòng đầu bằng `python -m venv .venv` (dùng đúng interpreter 3.12) hoặc đường dẫn đầy đủ tới `python.exe` của bản 3.12.

Nếu PowerShell chặn script activate, mở rộng quyền cho phiên hiện tại rồi chạy lại dòng activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Với `uv` (nhanh hơn pip):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

**3. Đặt checkpoint cảm xúc**

Chọn một trong ba cách:

| Cách | Thao tác |
| --- | --- |
| Mặc định (khuyến nghị) | Chép `best_b0.pt` vào `backend/models/best_b0.pt` |
| Đường dẫn tùy chọn | `$env:EMOTION_MODEL_PATH = 'E:\models\best_b0.pt'` |
| Tải từ Hugging Face Hub | `$env:EMOTION_MODEL_REPO = 'account/model-repo'` (thêm `EMOTION_MODEL_FILENAME` nếu tên file khác `best_b0.pt`) |

Hai file Caffe trong `backend/models/` (`deploy.prototxt`, `res10_...caffemodel`) là face detector, **không** thay thế được checkpoint cảm xúc.

**4. Khởi động backend**

Từ thư mục gốc, trong môi trường đã activate:

```powershell
uvicorn backend.main:app --port 8000
```

Hoặc nhấp đúp `start.bat` (script tự tạo/activate `.venv`, cài requirements rồi chạy uvicorn).

Khởi động thành công sẽ in ra `Loaded EfficientNet-B0 checkpoint: ...\backend\models\best_b0.pt (cpu)` và `Uvicorn running on http://127.0.0.1:8000`. Model chỉ được nạp một lần lúc import, nên request đầu tiên đã sẵn sàng.

**5. Mở giao diện**

Truy cập `http://localhost:8000`, chọn ảnh JPG/PNG/WebP (tối đa 10 MB) và bấm **Phân tích ảnh**.

**6. Gọi API trực tiếp**

```bash
curl -X POST http://localhost:8000/predict -F "image=@test.jpg"
```

Trong PowerShell, dùng `curl.exe` để không gọi nhầm alias `curl` của `Invoke-WebRequest`:

```powershell
curl.exe -X POST http://localhost:8000/predict -F "image=@.\test.jpg"
```

**7. Lỗi thường gặp**

| Hiện tượng | Nguyên nhân | Cách xử lý |
| --- | --- | --- |
| `FileNotFoundError: No emotion checkpoint found` | Thiếu `best_b0.pt` và chưa cấu hình biến môi trường | Làm bước 3 |
| `No Python at '"C:\Users\...\python.exe'` | `.venv` được tạo ở đường dẫn khác rồi copy/move sang đây | Tạo lại `.venv` tại thư mục hiện tại, hoặc sửa khóa `home` trong `.venv/pyvenv.cfg` cho đúng đường dẫn interpreter |
| `error: uv trampoline failed to canonicalize script path` | Shim `.exe` trong `.venv/Scripts` nhúng đường dẫn cũ | `uv pip install --python .venv\Scripts\python.exe --reinstall --no-deps uvicorn==0.38.0`, hoặc chạy `python -m uvicorn backend.main:app --port 8000` |
| `{"face_detected": false}` với ảnh rõ mặt | Mặt quá nhỏ/nghiêng so với ngưỡng `0.5` | Hạ `conf_thr` trong `backend/main.py` xuống `0.3`, hoặc crop sát khuôn mặt hơn |
| `[Errno 10048]` khi khởi động | Cổng 8000 đang bận | Đổi cổng: `--port 8001` |

## Quy trình xử lý ảnh

1. **Face Detection:** OpenCV DNN Res10 SSD tìm bounding box khuôn mặt. API dùng ngưỡng confidence phát hiện `0.5`.
2. **Crop Face:** Cắt khuôn mặt đầu tiên được phát hiện; tọa độ được giới hạn trong kích thước ảnh.
3. **Preprocessing:** Chuyển BGR sang RGB, resize thành `100×100`, đổi pixel về `[0, 1]`, rồi chuẩn hóa theo ImageNet:
   - Mean: `[0.485, 0.456, 0.406]`
   - Std: `[0.229, 0.224, 0.225]`
4. **EfficientNet:** EfficientNet-B0 tạo logits cho năm lớp cảm xúc.
5. **Prediction:** Softmax được dùng để lấy lớp có điểm cao nhất và confidence tương ứng. Nếu không phát hiện được mặt, API trả trạng thái `face_detected: false`.

Confidence là điểm softmax của model, không phải mức độ chắc chắn đã được hiệu chuẩn. Nếu ảnh có nhiều khuôn mặt, phiên bản hiện tại chỉ phân loại khuôn mặt đầu tiên.

## Cấu trúc dự án

```text
.
├── backend/
│   ├── main.py                  # FastAPI và endpoint /predict
│   ├── model_infer.py           # Load checkpoint và phân loại cảm xúc
│   ├── benchmark.py             # Đo kích thước, batch size, baseline và độ chính xác
│   ├── dnn/dnn_face.py          # Face detector OpenCV DNN
│   └── models/
│       ├── deploy.prototxt      # Cấu hình face detector
│       ├── res10_...caffemodel  # Trọng số face detector
│       └── best_b0.pt           # Checkpoint cảm xúc (local, không commit)
├── frontend/index.html         # Giao diện upload ảnh
├── Data/                        # Ảnh gốc, chia thư mục theo lớp (local)
├── Clean_Data/                  # Ảnh EDA giữ lại để train/đánh giá (local)
├── _no_face/                    # Ảnh lỗi hoặc không thấy mặt (local)
├── EDA.ipynb                   # Kiểm tra mặt và tạo dữ liệu sạch
└── Model_Building.ipynb         # Cấu hình model và đánh giá checkpoint
```

`Data/`, `Clean_Data/`, `_no_face/`, các CSV báo cáo và file `.pt` được ignore trong Git. Checkpoint phát hiện khuôn mặt là hai file Caffe riêng, không phải checkpoint phân loại cảm xúc.

## Chuẩn bị môi trường

Yêu cầu Python 3.12 và Windows PowerShell. Tại thư mục gốc dự án, tạo môi trường và cài dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu dùng `uv`:

```powershell
uv.exe venv --python 3.12 .venv
uv.exe pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

Để dùng notebook, chọn interpreter `.venv` làm kernel trong VS Code/Jupyter. Dataset không được tải tự động; cần đặt các ảnh theo cấu trúc lớp bên dưới.

## Dataset và EDA

Đặt dữ liệu ảnh gốc theo cấu trúc:

```text
Data/
├── Angry/
├── Fear/
├── Happy/
├── Sad/
└── Suprise/
```

Mở `EDA.ipynb` từ thư mục gốc dự án và chạy các cell theo thứ tự. Notebook dùng OpenCV DNN với ngưỡng `0.30`, giữ ảnh gốc và **sao chép** ảnh đã phân loại:

- Có ít nhất một khuôn mặt → `Clean_Data/<class>/`
- Không phát hiện mặt → `_no_face/<class>/`
- Không đọc được ảnh → `_no_face/<class>/` với tiền tố `BROKEN__`
- Không có mặt → `_no_face/<class>/` với tiền tố `NOFACE__`

Notebook tạo `clean_data_report.csv` và `no_face_report.csv`. Các file này và dataset được ignore, nên sẽ không xuất hiện trong commit thông thường.

Trong workspace hiện tại đã có sẵn `Data/`, `Clean_Data/`, `_no_face/` và các báo cáo. Nếu chỉ muốn dùng dữ liệu đã làm sạch, kiểm tra `Clean_Data/` trước; không cần chạy lại toàn bộ EDA.

## Huấn luyện và đánh giá

Cấu hình trong `Model_Building.ipynb` hiện mô tả:

- `timm` EfficientNet-B0, pretrained ImageNet, 5 output classes
- Kích thước ảnh `100×100`, batch size `64`, validation split `20%`, seed `42`
- Augmentation: resize/crop, lật ngang và ColorJitter
- AdamW, learning rate `1e-3`, weight decay `1e-4`; class weights bật
- Stem và hai block đầu được freeze; dropout `0.2`; cấu hình tối đa 25 epoch và patience 5

Lưu ý: các cell hiện có chưa thực hiện vòng lặp train và chưa lưu checkpoint. Cell đánh giá cuối notebook đọc `best_b0.pt`, tái tạo validation split và báo accuracy, macro precision/recall/F1, classification report và confusion matrix. Trong workspace hiện tại, checkpoint nằm ở `backend/models/best_b0.pt`; trước khi chạy cell đánh giá, đặt `CKPT_PATH = "./backend/models/best_b0.pt"`. Với checkpoint khác, cập nhật `CKPT_PATH` tương ứng.

## Chạy web demo

Checkpoint classifier cần có tại `backend/models/best_b0.pt`. Backend cũng hỗ trợ cấu hình đường dẫn hoặc Hugging Face Hub bằng biến môi trường:

```powershell
# Tùy chọn: dùng checkpoint ở vị trí khác
$env:EMOTION_MODEL_PATH = 'E:\path\to\best_b0.pt'

# Hoặc tải từ một model repository trên Hugging Face
$env:EMOTION_MODEL_REPO = 'account/model-repository'
$env:EMOTION_MODEL_FILENAME = 'best_b0.pt'
```

Khởi động từ thư mục gốc sau khi kích hoạt `.venv`:

```powershell
uvicorn backend.main:app --port 8000
```

Mở `http://localhost:8000`, chọn ảnh JPG/JPEG, PNG hoặc WebP tối đa 10 MB và bấm **Phân tích ảnh**. Giao diện hiển thị ảnh xem trước, trạng thái xử lý/lỗi, nhãn và confidence. Hướng dẫn từng bước (kèm xử lý lỗi) nằm ở mục *Hướng dẫn chạy dự án* phía trên.

### API `POST /predict`

Gửi multipart form-data với trường `image`:

```text
image: <file JPG, PNG hoặc WebP, tối đa 10 MB>
```

Kết quả khi tìm thấy mặt:

```json
{
  "face_detected": true,
  "emotion": "Happy",
  "score": 0.91,
  "bbox": [120, 45, 280, 230]
}
```

Khi không tìm thấy mặt, `face_detected` là `false`; định dạng không hỗ trợ, file quá lớn hoặc ảnh không giải mã được sẽ trả lỗi HTTP tương ứng.

## Kích thước model và benchmark

Toàn bộ số liệu dưới đây được đo trên **CPU** bằng `backend/benchmark.py` và tái lập được trên máy bạn. Môi trường đo: Windows, Intel64 Family 6 Model 154 (12 luồng), Python 3.12.13, `torch 2.9.0+cpu`, `timm 1.0.22`, ảnh vào `100×100`. Latency là trung vị của nhiều lần chạy, lấy vòng tốt nhất trong 3 vòng để loại nhiễu do tải nền. Máy có GPU sẽ nhanh hơn nhiều, nhất là ở batch nhỏ.

### Kích thước model

| Model | Tham số | Trọng số FP32 |
| --- | ---: | ---: |
| **EfficientNet-B0** (đang dùng) | **4,01 M** | **16,1 MB** |
| MobileNetV3-Small 1.0 | 1,52 M | 6,1 MB |
| ResNet18 | 11,18 M | 44,7 MB |

File `best_b0.pt` nặng 16,3 MB trên đĩa: 16,1 MB trọng số cộng metadata (`labels`, `img_size`, `epoch`, `val_f1`). Với 4 triệu tham số, model chạy thoải mái trên CPU và còn rất nhiều dư địa để lượng tử hóa hoặc export ONNX nếu cần deploy nhẹ hơn.

### Batch size (EfficientNet-B0, checkpoint đã train)

| Batch | Latency/batch | Latency/ảnh | Throughput |
| ---: | ---: | ---: | ---: |
| 1 | 32,9 ms | 32,9 ms | 30 ảnh/s |
| 8 | 57,3 ms | 7,2 ms | 140 ảnh/s |
| 16 | 77,9 ms | 4,9 ms | 205 ảnh/s |
| 32 | 134,9 ms | 4,2 ms | 237 ảnh/s |
| 64 | 232,3 ms | 3,6 ms | 275 ảnh/s |

Đọc bảng này:

- **Batch 1 chậm vì overhead, không phải vì tính toán.** Một ảnh tốn ~30 ms trong khi 32 ảnh chỉ tốn ~135 ms (4,2 ms/ảnh). Trên CPU, chi phí đồng bộ luồng cho một forward nhỏ chiếm phần lớn thời gian.
- **Batch lớn chỉ nên dùng cho xử lý hàng loạt/offline** (ví dụ chấm điểm cả `Clean_Data`): batch 64 cho throughput cao nhất, gấp ~9× batch 1.
- **API hiện tại chạy batch 1**, vì mỗi request mang đúng một ảnh. Vì vậy latency thực tế của người dùng ~60–70 ms/ảnh (xem bảng end-to-end bên dưới), không phải 4,2 ms.
- Con số batch 1 dao động 26–33 ms giữa các lần chạy; các batch từ 8 trở lên ổn định (sai khác dưới 3%).
- Notebook dùng `batch_size = 64` cho validation, khớp với cấu hình nhanh nhất ở trên.

### So sánh với model khác (cùng đầu vào 100×100, batch 32)

| Model | Tham số | Trọng số | Latency/32 ảnh | Throughput |
| --- | ---: | ---: | ---: | ---: |
| **EfficientNet-B0** (đã train) | 4,01 M | 16,1 MB | 126,9 ms | 252 ảnh/s |
| MobileNetV3-Small 1.0 | 1,52 M | 6,1 MB | 36,7 ms | 871 ảnh/s |
| ResNet18 | 11,18 M | 44,7 MB | 164,2 ms | 195 ảnh/s |

Hai model so sánh dùng trọng số khởi tạo ngẫu nhiên, nên bảng này **chỉ so sánh tốc độ và kích thước kiến trúc**, không so sánh độ chính xác (chưa train lại). Kết luận: MobileNetV3-Small nhanh hơn ~3,4× và nhỏ hơn 2,6×, là lựa chọn đáng thử nếu cần chạy trên thiết bị yếu — đổi `efficientnet_b0` thành `mobilenetv3_small_100` trong `Model_Building.ipynb` rồi train lại để so sánh công bằng. ResNet18 nặng gấp 2,8× và chậm hơn mà không có lợi thế rõ ràng ở kích thước ảnh nhỏ này.

### Độ chính xác so với baseline

Đo trên đúng tập validation của notebook (ImageFolder `Clean_Data`, `random_split` seed 42, 20%): **11.762 ảnh validation**, 47.049 ảnh train. Hai baseline:

- **HOG + nearest centroid**: `cv2.HOGDescriptor` (2.916 chiều) + phân lớp theo centroid gần nhất, train trên 3.000 ảnh stratified (~3,8 giây, không cần GPU). Đây là baseline thị giác cổ điển trước thời deep learning.
- **Majority class**: luôn dự đoán lớp nhiều nhất (`Happy`, 31% dữ liệu). Đây là mức sàn: model tệ hơn mức này là vô dụng.

| Phương pháp | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| **EfficientNet-B0 (đã train)** | **93,54%** | **93,17%** | **92,88%** | **92,99%** |
| HOG + nearest centroid | 37,83% | 36,66% | 35,59% | 26,39% |
| Majority class (Happy) | 31,27% | 6,25% | 20,00% | 9,53% |

Macro F1 đo được (92,99%) khớp với `val_f1 = 0,9299` lưu trong checkpoint, xác nhận split tái lập đúng và checkpoint này chính là model tốt nhất của lần train đó. Khoảng cách +65,6 điểm macro F1 so với baseline HOG cho thấy phần lớn năng lực đến từ đặc trưng học sâu, không phải từ việc dữ liệu dễ.

## Đánh giá model (accuracy, precision, recall và F1)

Tất cả chỉ số dưới đây tính trên **11.762 ảnh validation** — đúng split của notebook, seed 42, 20% — nên các ảnh này **không** được model nhìn thấy khi train.

Cách đọc bốn chỉ số, với một lớp cảm xúc bất kỳ:

- **Accuracy**: tỉ lệ đoán đúng trên toàn bộ ảnh. Con số tổng quan dễ hiểu nhất, nhưng che mất việc lớp nào yếu.
- **Precision**: trong số ảnh model *nói* là lớp này, bao nhiêu phần trăm đúng. Thấp nghĩa là model gán nhãn lớp này quá rộng tay (báo động giả).
- **Recall**: trong số ảnh *thật sự* thuộc lớp này, model bắt được bao nhiêu phần trăm. Thấp nghĩa là model bỏ sót lớp này.
- **F1**: trung bình điều hòa của precision và recall, cao chỉ khi cả hai đều cao. Đây là chỉ số nên so sánh giữa các lớp vì dataset mất cân bằng.

**Macro** = trung bình cộng của 5 lớp, mỗi lớp trọng số như nhau (phù hợp khi quan tâm lớp hiếm). **Weighted** = trung bình có trọng số theo số ảnh của từng lớp (gần với accuracy hơn).

### Chỉ số từng lớp cảm xúc

| Lớp | Số ảnh (support) | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Angry | 2.050 | 92,91% | 91,37% | 92,13% |
| Fear | 1.934 | 92,09% | **86,09%** | **88,99%** |
| Happy | 3.678 | **97,34%** | **97,58%** | **97,46%** |
| Sad | 2.441 | **88,93%** | 93,81% | 91,31% |
| Suprise | 1.659 | 94,57% | 95,54% | 95,05% |
| **Macro average** | 11.762 | 93,17% | 92,88% | 92,99% |

**Weighted F1: 93,52%** (gần accuracy vì các lớp khá cân bằng).

Nhận xét từ bảng:

- **Fear là lớp yếu nhất** (F1 88,99%): recall chỉ 86,09% — cứ 100 ảnh Fear thì bỏ sót ~14. Precision cao hơn recall, tức model thận trọng khi gán nhãn Fear nhưng vẫn bỏ sót.
- **Sad có xu hướng bị đoán nhầm sang**: recall 93,81% nhưng precision 88,93%, nghĩa là nhiều ảnh lớp khác (chủ yếu Fear) bị kéo vào Sad.
- **Happy gần như bão hòa** (97,46% F1) vì đặc trưng miệng cười rất khác biệt và lớp này cũng nhiều ảnh nhất.
- Chênh lệch F1 giữa lớp tốt nhất và tệ nhất là ~8,5 điểm, cho thấy model dùng được nhưng chưa đều tay giữa các cảm xúc.

### Confusion matrix

Hàng = nhãn thật, cột = nhãn model dự đoán, ô đậm là dự đoán đúng. Thứ tự lớp theo checkpoint: `Angry, Fear, Happy, Sad, Suprise`.

| Thật ↓ / Đoán → | Angry | Fear | Happy | Sad | Suprise | Tổng | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Angry** | **1.873** | 42 | 24 | 94 | 17 | 2.050 | 91,37% |
| **Fear** | 60 | **1.665** | 29 | 140 | 40 | 1.934 | 86,09% |
| **Happy** | 15 | 14 | **3.589** | 34 | 26 | 3.678 | 97,58% |
| **Sad** | 65 | 62 | 16 | **2.290** | 8 | 2.441 | 93,81% |
| **Suprise** | 3 | 25 | 29 | 17 | **1.585** | 1.659 | 95,54% |
| **Tổng dự đoán** | 2.016 | 1.808 | 3.687 | 2.575 | 1.676 | 11.762 | — |
| **Precision** | 92,91% | 92,09% | 97,34% | 88,93% | 94,57% | — | 93,54% acc |

Lỗi tập trung ở cặp **Fear ↔ Sad** (140 ảnh Fear bị đoán thành Sad, 62 ảnh Sad thành Fear — cộng lại là 202 trong tổng số 760 ảnh đoán sai): hai biểu cảm này chia sẻ nhiều đặc trưng khuôn mặt (lông mày nhíu, miệng khép). `Angry` cũng bị nhầm sang `Sad` (94 ảnh). Nếu cần cải thiện, ưu tiên bổ sung dữ liệu Fear/Sad và kiểm tra nhãn của hai lớp này hơn là tăng epoch.

## Chi phí end-to-end của API

Đo trên 15 ảnh trong `Clean_Data`, mỗi ảnh chạy đúng luồng của `POST /predict`:

| Bước | Thời gian (trung vị) |
| --- | ---: |
| Decode ảnh (`cv2.imdecode`) | 0,1 ms |
| Phát hiện mặt (Res10 SSD, 300×300) | 29,3 ms |
| Phân loại cảm xúc (EfficientNet-B0, 1 ảnh) | 34,0 ms |
| **Tổng** | **63,9 ms** |

Tức khoảng **15 ảnh/giây** cho một request đơn luồng. Face detection chiếm gần một nửa thời gian dù model rất nhẹ — nếu cần tăng throughput, tối ưu detector (chạy ở 300×300 với `cv2.dnn`, hoặc thay bằng detector nhẹ hơn) sẽ hiệu quả hơn là đổi classifier.

## Cách tái lập

```powershell
.\.venv\Scripts\Activate.ps1
python -m backend.benchmark                  # đầy đủ, khoảng 2 phút
python -m backend.benchmark --skip-accuracy  # chỉ kích thước + latency, khoảng 30 giây
python -m backend.benchmark --max-val 2000   # accuracy trên 2.000 ảnh val đầu tiên
```

Script in ra bảng Markdown đúng như trên, kèm bảng chỉ số từng lớp, weighted F1 và confusion matrix, dùng `--threads N` nếu muốn cố định số luồng CPU. Số liệu phụ thuộc phần cứng và tải máy, nên hãy chạy lại trên máy đích trước khi so sánh.

## Quản lý dữ liệu và model trong Git

- Không nên commit dataset ảnh vào Git: workspace hiện có khoảng 1,37 GB ảnh qua hơn 118 nghìn file. Việc này làm repository và các lần clone nặng; hãy lưu dataset ở ổ riêng hoặc kho lưu trữ dataset có quyền truy cập phù hợp.
- Chỉ chia sẻ/tải dữ liệu ảnh lên dịch vụ bên ngoài khi giấy phép dataset và quyền riêng tư cho phép.
- Checkpoint cảm xúc cũng đang bị ignore. Khi deploy, nên lưu checkpoint ở Hugging Face Hub hoặc object storage và cấu hình `EMOTION_MODEL_REPO`; không cần đưa file lớn vào lịch sử Git thông thường.
- `backend/README.txt` có thêm hướng dẫn định dạng checkpoint và cấu hình tải model.
