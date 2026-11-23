#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : sitl_yolo_vision_node_v3.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

版本:
    • [Vision - V3]
    • [純視覺] 將影像計算經緯度顯示於各項 ID 編號上

功能總覽:
    • SITL
    • OpenCV + GStreamer 接收共享記憶體最新影格
    • YOLO 偵測 + ByteTrack 產生追蹤 ID
    • 僅發布 /box 與 /box_center 數值結果, 不繪圖 && 不輸出影片

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import time
import threading
from typing import Optional
from dataclasses import dataclass

# 第三方套件
import cv2
import numpy as np

from ultralytics import YOLO
import supervision as sv

# ROS 2 Python API
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

# 專案內部模組庫
from yolo_msgs_pkg.msg import BoundingBox, BoundingBoxData
from yolo_msgs_pkg.msg import CenterBox, CenterBoxData


# ------------------------------------------------------------------------------------ #
# 常數 定義
# ------------------------------------------------------------------------------------ #
NODE_NAME = "sitl_yolo_vision_node"  # Node  節點名稱
NODE_VERSION = "V3"                  # Node  節點版本


# ------------------------------------------------------------------------------------ #
# Config dataclass (讀取參數)
# ------------------------------------------------------------------------------------ #
@dataclass
class YoloVisionConfig:
    # 參數 (yolo.yaml)
    model_path: str
    device: str
    imgsz: int
    conf:float

    # 參數 (stream.yaml)
    camera_source: str
    camera_width: int
    camera_height: int

    # 參數 (target.yaml)
    topic_prefix: str
    target_topic: str
    box_topic: str
    box_center_topic: str

    @classmethod
    def from_node(cls, node: Node) -> "YoloVisionConfig":
        # 宣告參數
        node.declare_parameter("model_path", "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/Gazebo-Cube.pt")
        node.declare_parameter("device", "cuda:0")
        node.declare_parameter("imgsz", 640)
        node.declare_parameter("conf", 0.5)

        node.declare_parameter("camera_source", "/tmp/gazebo_yolo.sock")
        node.declare_parameter("camera_width", 1280)
        node.declare_parameter("camera_height", 720)

        node.declare_parameter("topic_prefix", "")
        node.declare_parameter("target_topic", "/target_position")
        node.declare_parameter("box_topic", "/box")
        node.declare_parameter("box_center_topic", "/box_center")

        # 讀取參數
        model_path          = node.get_parameter("model_path").value
        device              = node.get_parameter("device").value
        imgsz               = node.get_parameter("imgsz").value
        conf                = node.get_parameter("conf").value

        camera_source       = node.get_parameter("camera_source").value
        camera_width        = node.get_parameter("camera_width").value
        camera_height       = node.get_parameter("camera_height").value

        topic_prefix        = node.get_parameter("topic_prefix").value
        target_suffix       = node.get_parameter("target_topic").value
        box_suffix          = node.get_parameter("box_topic").value
        box_center_suffix   = node.get_parameter("box_center_topic").value

        # 組合 其它 Topic 資訊 (前綴 + 話題名稱)
        def resolve_topic(prefix: str, suffix: str) -> str:
            p = prefix.rstrip("/")
            s = suffix.lstrip("/")
            return f"{p}/{s}"
        
        target_topic        = resolve_topic(topic_prefix, target_suffix)
        box_topic           = resolve_topic(topic_prefix, box_suffix)
        box_center_topic    = resolve_topic(topic_prefix, box_center_suffix)

        cfg = cls(
            model_path          = model_path,
            device              = device,
            imgsz               = imgsz,
            conf                = conf,

            camera_source       = camera_source,
            camera_width        = camera_width,
            camera_height       = camera_height,

            topic_prefix        = topic_prefix,
            target_topic        = target_topic,
            box_topic           = box_topic,
            box_center_topic    = box_center_topic,
        )

        log = node.get_logger().info
        log(f"[YAML]: yolo.yaml")
        log(f"[Param] model_path        : {cfg.model_path}")
        log(f"[Param] device            : {cfg.device}")
        log(f"[Param] imgsz             : {cfg.imgsz}")
        log(f"[Param] conf              : {cfg.conf}")
        log("------------------------------------------------------")
        log(f"[YAML]: stream.yaml")
        log(f"[Param] camera_source     : {cfg.camera_source}")
        log(f"[Param] camera_width      : {cfg.camera_width}")
        log(f"[Param] camera_height     : {cfg.camera_height}")
        log("------------------------------------------------------")
        log(f"[YAML]: target.yaml")
        log(f"[Param] topic_prefix      : {cfg.topic_prefix}")
        log(f"[Param] target_topic      : {cfg.target_topic}")
        log(f"[Param] box_topic         : {cfg.box_topic}")
        log(f"[Param] box_center_topic  : {cfg.box_center_topic}")
        log("------------------------------------------------------")

        return cfg


# ------------------------------------------------------------------------------------ #
# FrameBuffer 獲取影像來源並放置至暫存區
# ------------------------------------------------------------------------------------ #
class FrameBuffer:
    """
    打開影像流資訊來源

    args:
        • src       - 影像流地址
        • width     - 影像寬度
        • height    - 影像高度
        • timeout   - 最長等待時間 (秒)
    """
    def __init__(
        self, 
        src: str, 
        width: int, 
        height: int,
        timeout: float = 5.0
    ) -> None:
        
        if width <= 0 or height <= 0 or timeout <= 0:
            raise ValueError("影像寬高與 timeout 必須為正數")
        if not cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER):
            raise RuntimeError("目前 OpenCV 不支援 GStreamer, 請使用啟用此 backend 的版本")
        
        self._lock = threading.Lock()
        self._stopped = False
        self._first_frame = None
        self._width, self._height = width, height

        escaped_src = src.replace("\\", "\\\\").replace('"', '\\"')
        pipeline = (
            f'shmsrc socket-path="{escaped_src}" is-live=true do-timestamp=true ! '
            f"video/x-raw,format=BGR,width={width},height={height},framerate=0/1 ! "
            "appsink name=appsink max-buffers=1 drop=true sync=false "
            "enable-last-sample=false"
        )
        self._cap = cv2.VideoCapture(
            pipeline, cv2.CAP_GSTREAMER,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, max(1, int(timeout * 1000)),
             cv2.CAP_PROP_READ_TIMEOUT_MSEC, 500],
        )
        try:
            if not self._cap.isOpened():
                raise RuntimeError(f"無法開啟 SHM:{src}, 請確認 tee 已啟動")
            self._first_frame = self.read(timeout)
            if self._first_frame is None:
                raise RuntimeError(f"未收到 SHM 影格:{src}")
        except BaseException:
            self.release()
            raise

    # ------------------------ 讀取 FrameBuffer -------------------- #
    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        deadline = time.monotonic() + timeout
        with self._lock:
            if self._stopped:
                return None
            if self._first_frame is not None:
                frame, self._first_frame = self._first_frame, None
                return frame
            while time.monotonic() < deadline:
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    if frame.shape != (self._height, self._width, 3):
                        raise RuntimeError(f"SHM 影格尺寸或格式不符：{frame.shape}")
                    return frame
                time.sleep(0.01)
            return None

    # ---------------------------- 獲取畫面大小 ------------------------ #
    def get_frame_size(self):
        return self._width, self._height

    # ----------------------------- 釋放資源 ------------------------- #
    def release(self) -> None:
        with self._lock:
            self._stopped = True
            self._first_frame = None
            self._cap.release()


# ------------------------------------------------------------------------------------ #
# 定義 YoloSVEngine 類別 - YOLO 推論 & SuperVision 追蹤器
# ------------------------------------------------------------------------------------ #
class YoloSVEngine:
    """
    載入 YOLO 模型 & Supervison MOT 追蹤器

    args:
        • model_path    - 模型路徑      (str)
        • device        - 運算核心      (str: `cuda:0`)
        • imgsz         - 模型大小      (int: `640`)
        • conf          - 信心度閥值    (float: `0.5`)
    """

    def __init__(
        self, 
        model_path: str, 
        device: str = "cuda:0", 
        imgsz: int = 640, 
        conf: float = 0.5
    )-> None:
        
        self.model_path = model_path
        self.device     = device
        self.imgsz      = imgsz
        self.conf       = conf

        # 載入 YOLO 模型
        print("正在加載 YOLO 模型...")
        self.model = YOLO(self.model_path, task="detect")
        print("YOLO 模型加載完成")
        print("-----------------------------------------------------------------------")

        # 開啟 MOT 追蹤器 (SuperVision ByteTrack)
        self.tracker = sv.ByteTrack()

    # -------------------------- 模型推理 ------------------------ #
    def predict_frame(self, frame: np.ndarray) -> sv.Detections:
        """
        使用 YOLO 模型推理 並 傳入結果 -> SuperVision MOT 追蹤器 -> 輸出最終結果

        args:
            • frame     - 影像 BGR 矩陣  (np.ndarray)

        returns:
            • tracked   - Supervision 推論結果物件  (sv.Detections)
        """
        results = self.model.predict(
            source=frame,
            device=self.device,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False
        )
        det = sv.Detections.from_ultralytics(results[0])
        tracked = self.tracker.update_with_detections(detections=det)
        return tracked
    

# ------------------------------------------------------------------------------------ #
# ROS 結果發布
# ------------------------------------------------------------------------------------ #
class RosBridge:
    """
    建立 ROSBridge - 將最終 SuperVision 推論結果發布至 ROS2

    args:
        • node - ROS2 Node 節點 (Node)
    """
    def __init__(self, node: Node, cfg: YoloVisionConfig):
        self.node = node
        self.box_pub = self.node.create_publisher(
            BoundingBox, 
            cfg.box_topic, 
            qos_profile_sensor_data
        )
        self.box_center_pub = self.node.create_publisher(
            CenterBox, 
            cfg.box_center_topic, 
            qos_profile_sensor_data
        )

    # --------------------- 將 YOLO 結果發布至 ROS ----------------- #
    def publish_detections(self, detections: sv.Detections, model_names) -> None:
        now = self.node.get_clock().now().to_msg()

        bbox_msg = BoundingBox()
        bbox_msg.header.stamp = now

        center_msg = CenterBox()
        center_msg.header.stamp = now

        for box, cls, conf, tracker_id in zip(
            detections.xyxy,
            detections.class_id,
            detections.confidence,
            detections.tracker_id,
        ):
            # BoundingBoxData
            bbox_data = BoundingBoxData()
            bbox_data.tracker_id = int(tracker_id)
            bbox_data.label = model_names[int(cls)]
            bbox_data.confidence = float(conf)
            bbox_data.xmin = int(box[0])
            bbox_data.ymin = int(box[1])
            bbox_data.xmax = int(box[2])
            bbox_data.ymax = int(box[3])
            bbox_msg.data.append(bbox_data)

            # CenterBoxData 
            x_center = int((box[0] + box[2]) / 2)
            y_center = int((box[1] + box[3]) / 2)
            center_data = CenterBoxData()
            center_data.tracker_id = int(tracker_id)
            center_data.label = model_names[int(cls)]
            center_data.x_center = x_center
            center_data.y_center = y_center
            center_msg.data.append(center_data)

        self.box_pub.publish(bbox_msg)
        self.box_center_pub.publish(center_msg)


# ------------------------------------------------------------------------------------ #
# 主節點 (負責 ROS I/O + 狀態管理)
# ------------------------------------------------------------------------------------ #
class YoloVisionNode(Node):
    def __init__(self):
        # ----------------------------------------------------------------------
        # 1. 節點啟動訊息
        # ----------------------------------------------------------------------
        super().__init__(NODE_NAME)
        self.get_logger().info(f"🔴 [啟動({NODE_VERSION})]: {NODE_NAME} 節點")
        self.get_logger().info(f"🔴 [版本資訊]: 接收 GStreamer 影像流 發布偵測結果")
        self.get_logger().info("------------------------------------------------------")

        # ----------------------------------------------------------------------
        # 2. 初始化屬性
        # ----------------------------------------------------------------------
        self.frame_buffer = None

        # ----------------------------------------------------------------------
        # 3. 讀取參數 / ROSBridge 橋接器 / 影像暫存區 / YOLO 推論 + MOT 追蹤器 / 計時器
        # ----------------------------------------------------------------------
        try:
            self.cfg = YoloVisionConfig.from_node(self)
            self.rosbridge = RosBridge(self, self.cfg)
            self.frame_buffer = FrameBuffer(
                self.cfg.camera_source, 
                self.cfg.camera_width,
                self.cfg.camera_height, 
                timeout=5.0,
            )
            self.yolo = YoloSVEngine(
                self.cfg.model_path, 
                device=self.cfg.device,
                imgsz=self.cfg.imgsz, 
                conf=self.cfg.conf,
            )
            self._timer = self.create_timer(0.001, self._process_frame)
        except BaseException:
            if self.frame_buffer is not None:
                self.frame_buffer.release()
            self.destroy_node()
            raise

    # ----------------- 讀取 FrameBuffer 並開始 YOLO -------------- #
    def _process_frame(self) -> None:
        frame = self.frame_buffer.read(timeout=0.5)
        if frame is None:
            self.get_logger().warning("尚未收到 SHM 影格", throttle_duration_sec=5.0)
            return
        detections = self.yolo.predict_frame(frame)
        self.rosbridge.publish_detections(detections, self.yolo.model.names)

    # ------------------------- 關閉程式 ------------------------- #
    def cleanup(self) -> None:
        self._timer.cancel()
        self.frame_buffer.release()
        self.destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = YoloVisionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.cleanup()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
