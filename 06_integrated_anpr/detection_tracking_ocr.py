

import cv2 as cv 
import matplotlib.pyplot as plt 
from ultralytics import YOLO , solutions
from ultralytics.solutions.ocr import TextRecognizer
import pandas as pd




cap = cv.VideoCapture("cars.mp4")
width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)
total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
# skip = 20
fourcc = cv.VideoWriter_fourcc(*"mp4v")
out = cv.VideoWriter("output_video.mp4" , fourcc , fps/skip , (width,height))
recognizer = TextRecognizer(device = "cpu")

model = YOLO("/kaggle/input/models/huzifaulhaq/cardetectionmodel/other/default/1/best (4).pt")

plates_by_id = {}

for number_frame in range(total_frames):
    ret ,  frame = cap.read()
    if not ret:
        break
    results = model.track(
        frame , 
        persist = True,
        tracker = "bytetrack.yaml",
        conf = 0.5,
        verbose = False
        
    )
    result = results[0]
    annotated = result.plot()
    if result.boxes.id is not None:
        box = result.boxes.xyxy[0]
        track_id = int(result.boxes.id[0])

        x1 = int(box[0])
        y1 = int(box[1])
        x2 = int(box[2])
        y2 = int(box[3])

        if track_id not in plates_by_id:
            plate = frame[y1:y2 , x1:x2]

            text , conf = recognizer([plate])[0]
            text = text.strip().upper()
            if conf >= 0.8:
                plates_by_id[track_id] = text
        if track_id in plates_by_id:
            saved_text = plates_by_id[track_id]
            cv.putText(annotated, saved_text , (x1 , y1 -10) , cv.FONT_HERSHEY_SIMPLEX,1 ,(0,0,255),2)
    out.write(annotated)
cap.release()
out.release()
print(plates_by_id)

df = pd.DataFrame({
    "Track": list(plates_by_id.keys()),
    "Number_PLate": list(plates_by_id.values())
})

print(df)
df.to_csv("Number_PLates.csv" , index = False)

