# <div align="center">AESIL - Yolo 架構</div>

## <div align="center">目錄與檔案用途</div>

> ★ AESIL-Yolo 負責 YOLO 影像偵測與可選的 ByteTrack 多目標追蹤, 將偵測結果發布至 ROS2, 並將標註影像串流至 MediaMTX

```text
AESIL-Yolo/
|
|-- yolo_core_pkg/                      # YOLO 核心功能包, 提供設定, 推論引擎與 ROS2 結果發布
|   |
|   |-- yolo_core_pkg/                  # Python 模組目錄
|   |   |-- yolo_config.py              # 共用與硬體模型設定, ROS2 參數讀取, 驗證與模型路徑解析
|   |   `-- yolo_engine.py              # NVGPU / PiNPU 推論引擎與 YoloROSBridge 訊息發布元件
|   |
|   `-- model/                          # 模型權重與匯出工具
|       |-- YOLOv8/                     # YOLOv8 權重與 Hailo 模型, 類別及 NMS 設定
|       `-- YOLOv26/                    # YOLOv26 模型權重
|
|-- yolo_pkg/                           # YOLO 應用功能包, 組裝來源, 推論模式與影像串流
|   |
|   |-- yolo_pkg/                       # Python 模組目錄
|   |   |-- yolo_node.py                # 主入口, 選擇模式並組裝來源, 推論, ROS2 與串流元件
|   |   |-- base_yolo/
|   |   |   |-- _base_yolo.py           # 共用基底, 模型覆寫, 硬體選擇, 推論與可選 ByteTrack
|   |   |   `-- _overlay.py             # 繪製 FPS 與推論延遲, 定期更新顯示數值
|   |   |-- yolo/
|   |   |   `-- _yolo.py                # YoloMode, 純偵測模式與類別, 信心度標註
|   |   `-- yolo_sv/
|   |       `-- _yolo_sv.py             # YoloSVMode, 啟用 ByteTrack 並標註追蹤 ID
|   |
|   |-- launch/
|   |   |-- yolo.launch                 # 對外啟動入口, 傳入來源, 硬體, 模式與可選模型覆寫
|   |   `-- node.launch                 # 載入 YAML 並啟動 yolo_node
|   |
|   `-- config/
|       |-- source.yaml                 # V4L2, RTSP, UDP, SHM, Pi MIPI 的來源參數
|       |-- yolo.yaml                   # ROS2 話題與 NVGPU / PiNPU 模型設定
|       `-- streaming.yaml              # MediaMTX RTSP 輸出網址, FPS 與位元率
|
`-- yolo_msgs_pkg/                      # YOLO 偵測結果的 ROS2 訊息定義
    |
    `-- msg/
        |-- BoundingBox.msg             # 含 Header 與多個偵測框的訊息
        |-- BoundingBoxData.msg         # 單一框的追蹤 ID, 類別, 信心度與邊界座標
        |-- CenterBox.msg               # 含 Header 與多個框中心的訊息
        `-- CenterBoxData.msg           # 單一框的追蹤 ID, 類別與中心座標
```

---

## <div align="center">執行流程</div>

```text
yolo.launch
    |
    v
node.launch + source.yaml + yolo.yaml + streaming.yaml
    |
    v
yolo_node.py
    |
    |-- source -> vision_core_pkg.FrameBufferFactory -> 對應 FrameBuffer
    |
    |-- mode
    |   |-- yolo    -> YoloMode   -> YOLO 偵測
    |   `-- yolo_sv -> YoloSVMode -> YOLO 偵測 + ByteTrack
    |       |
    |       `-- 共用 BaseYoloMode, 依 hardware 載入模型
    |           |-- NVGPU -> NVGPUYoloSVEngine
    |           `-- PiNPU -> PiNPUYoloSVEngine
    |
    |-- 偵測結果 -> YoloROSBridge -> /box 與 /box_center
    |
    `-- 模式標註 + YoloOverlay -> GStreamerStreamingOutput -> MediaMTX RTSP
```
---
