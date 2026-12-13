



import cv2 as cv 
import matplotlib.pyplot as plt 
from ultralytics import YOLO , solutions


cap = cv.VideoCapture("cars.mp4")
ret ,  frame = cap.read()
print(ret , frame.shape)
plt.imshow(frame)

model  = YOLO("/kaggle/input/models/huzifaulhaq/cardetectionmodel/other/default/1/best (4).pt")

result = model.predict(frame)
results = result[0].plot()
plt.imshow(results)

box = result[0].boxes.xyxy[0]
box

x1 = int(box[0])
y1 = int(box[1])
x2 = int(box[2])
y2 = int(box[3])

frame = frame[y1:y2 , x1:x2]
plt.imshow(frame)

from ultralytics.solutions.ocr import TextRecognizer

recognizer = TextRecognizer(device = "cpu")
result = recognizer([frame])
result