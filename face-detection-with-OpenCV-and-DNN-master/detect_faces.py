# USAGE
# python detect_faces.py --image rooster.jpg --prototxt deploy.prototxt.txt --model res10_300x300_ssd_iter_140000.caffemodel


import numpy as np
import argparse
import cv2,sys

# giả lập tham số dòng lệnh để chạy trong môi trường Jupyter Notebook
# nhớ chỉnh lại đường dẫn cho phù hợp với máy 
sys.argv = [
  "detect_faces.py",
  "-i", r"d:\Machine Learning\MockProject\face-detection-with-OpenCV-and-DNN-master\Mrbao.jpg",
  "-p", r"d:\Machine Learning\MockProject\face-detection-with-OpenCV-and-DNN-master\deploy.prototxt.txt",
  "-m", r"d:\Machine Learning\MockProject\face-detection-with-OpenCV-and-DNN-master\res10_300x300_ssd_iter_140000.caffemodel",
  "-c", "0.3"
]
# xây dựng argument parse và phân tích các argument
ap = argparse.ArgumentParser()	
ap.add_argument("-i", "--image", required=True,
	help="path to input image")
ap.add_argument("-p", "--prototxt", required=True,
	help="path to Caffe 'deploy' prototxt file")
ap.add_argument("-m", "--model", required=True,
	help="path to Caffe pre-trained model")
ap.add_argument("-c", "--confidence", type=float, default=0.5,
	help="minimum probability to filter weak detections")
args = vars(ap.parse_args())

#tải mô hình tuần tự hóa của từ disk
print("[INFO] loading model...")
net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])	
# tải hình ảnh đầu vào và xây dựng một blob đầu vào cho hình ảnh
# bằng cách cố định thay đổi kích thước thành 300x300 pixel và sau đó chuẩn hóa nó
image = cv2.imread(args["image"])
(h, w) = image.shape[:2]
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
	(300, 300), (104.0, 177.0, 123.0))

# đưa blob qua mạng và lấy về các kết quả phát hiện (detections)
# và các dự đoán
print("[INFO] computing object detections...")
net.setInput(blob)
detections = net.forward()

# lặp qua các kết quả phát hiện
for i in range(0, detections.shape[2]):
	# lấy độ confidence (xác suất) gắn với
	# dự đoán
	confidence = detections[0, 0, i, 2]

	# lọc bỏ các phát hiện yếu bằng cách đảm bảo `confidence`
	# lớn hơn ngưỡng tối thiểu
	if confidence > args["confidence"]:
		# tính toán toạ độ (x, y) của box giới hạn cho
		# đối tượng
		box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
		(startX, startY, endX, endY) = box.astype("int")
 
		# vẽ hộp giới hạn của khuôn mặt cùng với
		# xác suất tương ứng
		text = "{:.2f}%".format(confidence * 100)
		y = startY - 10 if startY - 10 > 10 else startY + 10
		cv2.rectangle(image, (startX, startY), (endX, endY),
			(0, 0, 255), 2)
		cv2.putText(image, text, (startX, y),
			cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

# hiển thị đầu ra hình ảnh với các hộp giới hạn khuôn mặt được vẽ
cv2.imshow("Output", image)
cv2.waitKey(0)

if __name__ == "__main__":
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from dnn_face import load_dnn, detect_faces
    net = load_dnn(args["prototxt"], args["model"])
    image = cv2.imread(args["image"])
    boxes = detect_faces(image, net, conf_thr=args["confidence"], return_all=True)

    for (startX, startY, endX, endY, conf) in boxes:
        text = f"{conf*100:.2f}%"
        y = startY - 10 if startY - 10 > 10 else startY + 10
        cv2.rectangle(image, (startX, startY), (endX, endY), (0,0,255), 2)
        cv2.putText(image, text, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255), 2)

    cv2.imshow("Output", image)
    cv2.waitKey(0)