image = cv.imread("/kaggle/input/datasets/huzifaulhaq/images/images.jpg")
plt.imshow(image)
from ultralytics import solutions , YOLO
ocr =solutions.OCR(
    model = "yolo26n-text.pt",
    device = "cpu",
    imgsz = 640,
    show = False
)
result = ocr(image)
annotated = result.plot_im
plt.imshow(annotated)

for item in result.texts:
    print(item["text"])