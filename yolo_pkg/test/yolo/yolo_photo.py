from ultralytics import YOLO
import cv2

# =========================
# 1. 載入 YOLO 模型
# =========================
model_path = "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/Car.pt"
model = YOLO(model_path)

# =========================
# 2. 指定要檢測的照片
# =========================
image_path = "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/test/yolo/photo/test05.jpg"

# =========================
# 3. YOLO 推論
# =========================
results = model.predict(
    source=image_path,
    conf=0.3,       # 信心值門檻
    imgsz=640       # 輸入影像大小
)

# =========================
# 4. 取得畫好框的圖片
# =========================
result = results[0]
image = result.plot()

# =========================
# 5. 顯示結果
# =========================
cv2.imshow("YOLO Detection", image)

print("Press any key to exit...")
cv2.waitKey(0)
cv2.destroyAllWindows()

# =========================
# 6. 儲存結果
# =========================
cv2.imwrite("result.jpg", image)

print("Detection finished!")
print("Saved as result.jpg")