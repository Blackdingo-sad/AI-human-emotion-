## Phát hiện khuôn mặt bằng OpenCV và Deep Neural Network

![Detected faces](detected.png)

### How to run?

Dùng với ảnh:
```console
$ python detect_faces.py --image group.jpg --prototxt deploy.prototxt.txt --model \
res10_300x300_ssd_iter_140000.caffemodel
```

Dùng với ảnh:
```console
$ python detect_faces_video.py --prototxt deploy.prototxt.txt --model \
res10_300x300_ssd_iter_140000.caffemodel
```
    