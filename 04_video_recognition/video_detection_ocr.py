cap = cv.VideoCapture("cars.mp4")
width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)
total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
skip = 20
fourcc = cv.VideoWriter_fourcc(*"mp4v")
out = cv.VideoWriter("output_video.mp4" , fourcc , fps/skip , (width,height))
plates = []

for frame_number in range(total_frames):
    ret, frame = cap.read()
    if not ret:
        break
    if frame_number % skip != 0:
        continue
    results = model.predict(frame)
    result = results[0]
    if len(result.boxes)>0:
        box = result.boxes.xyxy[0]
        x1 = int(box[0])
        y1 = int(box[1])
        x2 = int(box[2])
        y2 = int(box[3])
        plate = frame[y1:y2 ,  x1:x2]
        text , conf = recognizer([plate])[0]
        text = text.strip().upper()
        cv.rectangle(frame, (x1,y1), (x2,y2),(0,255,0),2)
        cv.putText(frame , text , (x1, y1), cv.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        if conf >= 0.8 and text not in plate:
            plates.append(text)
    out.write(frame)
cap.release()
out.release()
    

print(plates)
