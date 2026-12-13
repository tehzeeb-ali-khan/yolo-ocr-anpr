import cv2 as cv
import matplotlib.pyplot as plt




from ultralytics import solutions , YOLO 


image = cv.imread("/kaggle/input/datasets/huzifaulhaq/carimage/car10.jpg")
plt.imshow(image)

annotated = cv.cvtColor(image , cv.COLOR_BGR2RGB)

plt.imshow(annotated)

top = 150
bottom = 200
left = 150
right = 200

crop = image[top:bottom , left : right]
plt.imshow(crop)


drawing  = image.copy()
cv.rectangle(drawing , (223,325) , (533,555) , (255,0,0) , 5)
# cv.rectangle(drawing , (top,left) , (,right) , (0,255,0) , 5)

plt.imshow(drawing)