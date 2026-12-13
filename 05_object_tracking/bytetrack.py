result = model.track(
    source = "/kaggle/working/cars.mp4",
    tracker = "bytetrack.yaml",
    persist = True,
    conf = 0.5,
    stream = True,
    save = True

)
for r in result:
    pass