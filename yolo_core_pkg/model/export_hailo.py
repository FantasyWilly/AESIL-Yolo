from ultralytics import YOLO

MODEL_PATH = (
    "/home/fantasywilly/camera_ws/src/"
    "AESIL-Yolo/yolo_core_pkg/model/YOLOv8/Car.pt"
)

model = YOLO(MODEL_PATH)

output = model.export(format="hailo", name="hailo8l")
print(output)