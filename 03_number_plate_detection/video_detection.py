model  = YOLO("/kaggle/input/models/huzifaulhaq/cardetectionmodel/other/default/1/best (4).pt")

results = model.predict(
    source="/kaggle/working/cars.mp4", 
    save=True, 
    stream=True
)

for r in results:
    pass
