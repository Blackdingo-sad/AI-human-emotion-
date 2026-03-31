# CÁCH DÙNG
# python detect_faces_video.py --prototxt deploy.prototxt.txt --model res10_300x300_ssd_iter_140000.caffemodel

# import các thư viện cần thiết
from imutils.video import VideoStream
import numpy as np
import argparse
import imutils
import time
import cv2,sys

# giả lập tham số dòng lệnh để chạy trong môi trường Jupyter Notebook
# nhớ chỉnh lại đường dẫn cho phù hợp với máy 
sys.argv = [
  "detect_faces_video.py",
  "-p", r"c:\Users\DELL\OneDrive\Desktop\Machine Learning\MockProject\face-detection-with-OpenCV-and-DNN-master\deploy.prototxt.txt",
  "-m", r"c:\Users\DELL\OneDrive\Desktop\Machine Learning\MockProject\face-detection-with-OpenCV-and-DNN-master\res10_300x300_ssd_iter_140000.caffemodel",
  "-c", "0.3"
]

# tạo bộ phân tích tham số dòng lệnh và parse các tham số
ap = argparse.ArgumentParser()
ap.add_argument("-p", "--prototxt", required=True,
	help="path to Caffe 'deploy' prototxt file")
ap.add_argument("-m", "--model", required=True,
	help="path to Caffe pre-trained model")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
	help="minimum probability to filter weak detections")
args = vars(ap.parse_args())


# nạp mô hình đã tuần tự hóa từ đĩa
print("[INFO] loading model...")
net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])
# khởi tạo luồng video và chờ cảm biến camera khởi động ổn định
print("[INFO] starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)

# lặp qua từng khung hình từ luồng video
while True:
	# lấy khung hình từ luồng video chạy trên thread riêng và đổi kích thước
	# để chiều rộng tối đa là 400 pixel
	frame = vs.read()
	frame = imutils.resize(frame, width=400)
 
	# lấy kích thước khung hình và chuyển khung hình thành blob
	(h, w) = frame.shape[:2]
	blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
		(300, 300), (104.0, 177.0, 123.0))
 
	# đưa blob qua mạng và nhận về các phát hiện (detections) và dự đoán
	net.setInput(blob)
	detections = net.forward()

	# lặp qua các phát hiện
	for i in range(0, detections.shape[2]):
		# lấy độ tin cậy (xác suất) gắn với dự đoán
		confidence = detections[0, 0, i, 2]

		# lọc bỏ các phát hiện yếu bằng cách đảm bảo `confidence`
		# lớn hơn ngưỡng tối thiểu
		if confidence < args["confidence"]:
			continue

		# tính toán tọa độ (x, y) của hộp giới hạn cho đối tượng
		box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
		(startX, startY, endX, endY) = box.astype("int")
 
		# vẽ hộp giới hạn của khuôn mặt cùng với xác suất đi kèm
		text = "{:.2f}%".format(confidence * 100)
		y = startY - 10 if startY - 10 > 10 else startY + 10
		cv2.rectangle(frame, (startX, startY), (endX, endY),
			(0, 0, 255), 2)
		cv2.putText(frame, text, (startX, y),
			cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

	# hiển thị khung hình đầu ra
	cv2.imshow("Frame", frame)
	key = cv2.waitKey(1) & 0xFF
 
	# nếu phím `q` được nhấn thì thoát vòng lặp
	if key == ord("q"):
		break

# dọn dẹp tài nguyên
cv2.destroyAllWindows()
vs.stop()
