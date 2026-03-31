import cv2, numpy as np

def load_dnn(prototxt, caffemodel):
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    return net

def detect_faces(img_bgr, net, conf_thr=0.5, return_all=True):
    h, w = img_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img_bgr, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    dets = net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf >= conf_thr:
            x1, y1, x2, y2 = (dets[0,0,i,3:7] * np.array([w,h,w,h])).astype(int)
            boxes.append((x1, y1, x2, y2, conf))
            if not return_all:
                break
    return boxes
