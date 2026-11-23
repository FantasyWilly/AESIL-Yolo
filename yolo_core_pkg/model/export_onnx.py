from ultralytics import YOLO

model = YOLO(
    "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/Mat.pt"
)

output = model.export(
    format="onnx",
    imgsz=640,
    opset=11,
    simplify=True,
    dynamic=False,
    batch=1,
)

print(f"ONNX exported: {output}")