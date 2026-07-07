from ultralytics import YOLO

model = YOLO("runs/detect/train-4/weights/best.pt")

results = model.predict(
    source="data/images/val/52.jpg",
    save=True,
    conf=0.25
)