from ultralytics import YOLO

model = YOLO("runs/detect/train-6/weights/best.pt")

results = model.predict(
    source="data/images/val/book_71.jpg",
    save=True,
    conf=0.25
)