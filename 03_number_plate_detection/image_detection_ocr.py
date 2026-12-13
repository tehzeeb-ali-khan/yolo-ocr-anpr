car = cv.imread("/kaggle/input/datasets/huzifaulhaq/carimage/car10.jpg")
model = YOLO("/kaggle/input/models/huzifaulhaq/cardetectionmodel/other/default/1/best (4).pt")
result = model.predict(car)
results  = result[0]
annotated = results.plot()
plt.imshow(annotated)


len(results.boxes)
box = results.boxes.xyxy[0]
print(box)
x1 = int(box[0])
y1 = int(box[1])
x2 = int(box[2])
y2 = int(box[3])
print(x1,y1,x2,y2)


plate = car[y1:y2 , x1:x2]
plt.imshow(plate)


from ultralytics.solutions.ocr import TextRecognizer
recognizer = TextRecognizer(device="cpu")
result = recognizer([plate])
text , conf = result[0]
print(f'text:{text} , conf{conf}')

ocr = solutions.OCR()

result = ocr(plate)

print(result.texts)

for item in result.texts:
    if item["confidence"] > 0.80:
        print(f"Text: {item['text']}, Conf: {item['confidence']:.2f}")


plt.imshow(cv.cvtColor(result.plot_im , cv.COLOR_BGR2RGB))