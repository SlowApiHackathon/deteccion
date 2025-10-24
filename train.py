
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# Train on your dataset
model.train(
    data="/home/napo/potholes_detection/data.yaml",
    epochs=5,
    imgsz=416,
    batch=4,
    name="pothole_detector"
)
