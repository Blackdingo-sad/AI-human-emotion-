_Phần EDA này sẽ tự động kiểm tra mỗi ảnh trong Data xem có khuôn mặt hay không để dọn sạch dataset trước khi train.
những ảnh dùng để Train sẽ để trong Clean_Data, những ảnh bị lỗi thì mình sẽ để trong _no_faces.
_Mình sử dụng OpenCV DNN (Res10-SSD với Caffe) để nhận diện khuôn mặt nhưng mà nó không quá tốt nên khi kiểm tra ảnh lỗi trong _no_faces sẽ có vài bức ảnh có khuôn mặt vào trong đó, nếu bạn cải thiện được oke nhá. (có thể giảm thiểu nếu giảm độ confidence xuống 0.2)
_Mình thì copy ảnh xong đưa sang file khác nên nó sẽ chạy rất lâu, mình không muốn xóa dữ liệu gốc nên làm vậy.
_Còn về trihf tự chạy Code thì: 
  -bạn chạy Detect_faces.py trong "face-detection-with-OpenCV-and-DNN-master" trước
  -rồi dnn_face.py rồi mới đên EDA.ipynb (trong EDA, mình có comment nên nhớ đọc để tránh chạy code lâu, nếu không sợ lâu thì thôi)