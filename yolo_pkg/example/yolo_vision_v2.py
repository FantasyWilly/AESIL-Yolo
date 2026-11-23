#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_vision_v2.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

版本:
    • [Vision - V2]
    • [純視覺] 將影像計算經緯度顯示於各項 ID 編號上

功能總覽:
    • 啟用 YOLO 影像辨識
    • 啟用 SuperVision 追蹤器
    • 接收 目標經緯度資訊並貼上畫面上
    • 添加 左下角顯示經緯度

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import time
import shlex
import threading
import subprocess
from typing import Optional, Tuple
from dataclasses import dataclass
from queue import Empty, Full, Queue

# 第三方套件
import cv2
import numpy as np

from ultralytics import YOLO
import supervision as sv

# ROS 2 Python API
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import MultiThreadedExecutor

# 專案內部模組庫
from yolo_msgs_pkg.msg import BoundingBox, BoundingBoxData
from yolo_msgs_pkg.msg import CenterBox, CenterBoxData
from target_position_msgs_pkg.msg import TargetPosition


# ------------------------------------------------------------------------------------ #
# 常數 定義
# ------------------------------------------------------------------------------------ #
NODE_NAME = "yolo_vision_node"  # Node  節點名稱
NODE_VERSION = "V2"             # Node  節點版本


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
    server_url: str
    server_fps: int
    server_bitrate: str

    # 參數 (target.yaml)
    topic_prefix: str
    target_topic: str
    box_topic: str
    box_center_topic: str

    @classmethod
    def from_node(cls, node: Node) -> "YoloVisionConfig":
        # 宣告參數
        node.declare_parameter("model_path", "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/Car.pt")
        node.declare_parameter("device", "cuda:0")
        node.declare_parameter("imgsz", 640)
        node.declare_parameter("conf", 0.5)

        node.declare_parameter(
            "camera_source",
            "rtsp://user:user@192.168.168.108:554/"
            "cam/realmonitor?channel=1&subtype=0",
        )
        node.declare_parameter("server_url", "rtsp://127.0.0.1:8554/live/stream")
        node.declare_parameter("server_fps", 25)
        node.declare_parameter("server_bitrate", "2M")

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
        server_url          = node.get_parameter("server_url").value
        server_fps          = node.get_parameter("server_fps").value
        server_bitrate      = node.get_parameter("server_bitrate").value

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
            server_url          = server_url,
            server_fps          = server_fps,
            server_bitrate      = server_bitrate,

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
        log(f"[Param] server_url        : {cfg.server_url}")
        log(f"[Param] server_fps        : {cfg.server_fps}")
        log(f"[Param] server_bitrate    : {cfg.server_bitrate}")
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
    獲取影像流 & 放置至暫存區

    **初始化流程**
        • 嘗試打開 RTSP 影像流地址 
        • 建立 暫存區
        • 建立 Stop 停止接收影像旗標
        • 建立多執行續流程
    """
    def __init__(
        self,
        src: str,
        timeout: float = 5.0,
        retry: int = 1,
        backend: int | None = None,
    ) -> None:
        
        self._cap = self._open_with_timeout(src, timeout, retry, backend)
        self._queue: Queue[np.ndarray] = Queue(maxsize=1)
        self._stopped = False
        threading.Thread(target=self._reader, daemon=True).start()

    # ------------------------------- 接收 RTSP 影像流  -------------------------------- # 
    @staticmethod
    def _open_with_timeout(
        src: str, 
        timeout: float, 
        retry: int, 
        backend: int | None
    ) -> cv2.VideoCapture:
        """
        打開影像流資訊來源

        args:
            • src       - 影像流地址
            • timeout   - 最長等待時間 (秒)
            • retry     - 嘗試重新打開次數
            • backend   - 選擇 cv2 打開影像流的使用方式

        returns:
            • cap       - 傳回 cv2.VideoCapture 物件
        """

        for _ in range(1, retry + 1):
            container: dict[str, Optional[cv2.VideoCapture]] = {"cap": None}

            def _target() -> None:
                if backend is None:
                    container["cap"] = cv2.VideoCapture(src)
                else:
                    container["cap"] = cv2.VideoCapture(src, backend)

            thread = threading.Thread(target=_target, daemon=True)
            thread.start()
            thread.join(timeout)

            if thread.is_alive():
                raise RuntimeError(
                    "OpenCV 嘗試打開影像來源逾時 (" + src + ")"
                )

            cap = container["cap"]
            if cap and cap.isOpened():
                return cap

            time.sleep(0.5)

        raise RuntimeError(f"無法在 {retry} 次嘗試內打開 {src}")
    
    # --------------------------------- 獲取影像大小 ----------------------------------- #
    def get_frame_size(self):
        width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height
    
    # ------------------------------- 放置影像至 Queue --------------------------------- #
    def _reader(self) -> None:
        while not self._stopped:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            try:
                self._queue.get_nowait()
            except Empty:
                pass
            try:
                self._queue.put_nowait(frame)
            except Full:
                pass

    # ----------------------------- 從佇列取出最新一張影格 ------------------------------- #
    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    # ------------------------------ 關閉影像 & 釋放資源 -------------------------------- #
    def release(self) -> None:
        self._stopped = True
        if self._cap.isOpened():
            self._cap.release()


# ------------------------------------------------------------------------------------ #
# 定義 YoloSVEngine 類別 - YOLO 推論 & SuperVision 追蹤器
# ------------------------------------------------------------------------------------ #
class YoloSVEngine:
    """
    載入 YOLO 模型 & Supervison 追蹤器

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

        # 啟用 supervision tracker
        self.tracker = sv.ByteTrack()

    # ----------------------------------- 模型推理 ------------------------------------- #
    def predict_frame(self, frame: np.ndarray) -> sv.Detections:
        """
        使用 YOLO 模型推理 並 傳入結果 -> SuperVision 追蹤器 -> 輸出最終結果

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
        )
        det = sv.Detections.from_ultralytics(results[0])
        tracked = self.tracker.update_with_detections(detections=det)
        return tracked
    

# ------------------------------------------------------------------------------------ #
# FFmpegStreamer: start / write_frame / stop
# ------------------------------------------------------------------------------------ #
class FFmpegStreamer:
    """
    以 rawvideo stdin 推給 ffmpeg -> RTSP

    args:
        • rtsp_url  - 影像串流地址  (str)
        • fps       - 輸出影像 FPS  (int: `30`)
        • bitrate   - 視頻碼率  (str: `4M`)

    """
    def __init__(
        self, 
        rtsp_url: str, 
        fps: int = 30, 
        bitrate: str = "2M"
    ) -> None:
        
        self.rtsp_url = rtsp_url
        self.fps = fps
        self.bitrate = bitrate
        self.ffmpeg: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    # ---------------------------- FFmpeg 建立推流管道 --------------------------------- #
    def start(self, width: int, height: int) -> None:
        """
        啟動 FFmpeg 開啟 影像流管道 

        args:
            • width     - 影像寬度  (int)
            • height    - 影像高度  (int)
        """

        with self._lock:
            if self.ffmpeg:
                self.stop()
            cmd = (
                "ffmpeg -y -f rawvideo -pix_fmt bgr24 "
                f"-s {width}x{height} "
                f"-r {self.fps} -i - "
                "-c:v libx264 -preset ultrafast -tune zerolatency "
                f"-b:v {self.bitrate} -bufsize {self.bitrate} "
                f"-pix_fmt yuv420p -g {self.fps} -an "
                f"-f rtsp {self.rtsp_url}"
            )
            args = shlex.split(cmd)
            print(f"FFmpegStreamer: starting ffmpeg -> {self.rtsp_url}")
            self.ffmpeg = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

    # ---------------------- 影像流輸入 ffmpeg.stdin 管道內 ---------------------------- #
    def write_frame(self, frame: np.ndarray) -> None:
        """
        將影像流輸入至 ffmpeg.stdin 管道

        args:
            • frame     - 影像 BGR 矩陣  (np.ndarray)
        """
        if not self.ffmpeg or self.ffmpeg.stdin is None:
            raise BrokenPipeError("FFmpeg 尚未啟動")
        try:
            self.ffmpeg.stdin.write(frame.tobytes())
        except (BrokenPipeError, IOError) as e:
            print(f"FFmpegStreamer: 寫入錯誤 {e}")
            self.stop()
            raise

    # ------------------------- 關閉 ffmpeg.stdin 管道-------------------------------- #
    def stop(self) -> None:
        """
        將 ffmpeg.stdin 通道關閉
        """

        with self._lock:
            if not self.ffmpeg:
                return
            try:
                if self.ffmpeg.stdin:
                    self.ffmpeg.stdin.close()
            except Exception:
                pass
            try:
                self.ffmpeg.terminate()
                self.ffmpeg.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    self.ffmpeg.kill()
                except Exception:
                    pass
            except Exception:
                pass
            self.ffmpeg = None
            print("FFmpegStreamer: 停止串流")


# ------------------------------------------------------------------------------------ #
# RosBridge: handle ROS topics (publish detections, subscribe gps)
# ------------------------------------------------------------------------------------ #
class RosBridge:
    """
    建立 ROSBridge - 將最終 SuperVision 推論結果發布至 ROS2

    args:
        • node - ROS2 Node 節點 (Node)
    """

    def __init__(self, node: Node, cfg: YoloVisionConfig):
        self.node = node
        self._gps_lock = threading.Lock()
        self._gps_map: dict[int, Tuple[float, float]] = {}
        self._t_gps: dict[int, Time] = {}

        self.node.create_subscription(
            TargetPosition,
            cfg.target_topic,
            self._target_gps_callback,
            qos_profile_sensor_data
        )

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

    # ---------------------------- 訂閱 目標經緯度資訊 ---------------------------------- #
    def _target_gps_callback(self, msg: TargetPosition) -> None:
        tracker_id = int(msg.tracker_id)
        lat = round(msg.position.latitude, 7)
        lon = round(msg.position.longitude, 7)
        now = self.node.get_clock().now()

        with self._gps_lock:
            self._gps_map[tracker_id] = (lat, lon)
            self._t_gps[tracker_id] = now

    # ------------------- 發送 [Key] -> (latitude, longitude) ------------------------ #
    def get_target_position(self, tracker_id: int) -> Tuple[float, float]:
        now = self.node.get_clock().now()
        timeout = Duration(seconds=1.0)

        with self._gps_lock:
            if tracker_id not in self._gps_map:
                return (0.0, 0.0)
            if (now - self._t_gps[tracker_id]) > timeout:
                return (0.0, 0.0)
            return self._gps_map[tracker_id]

    # ----------------- 將 SuperVision 推論結果傳入 ROS2 消息發布 ------------------------ #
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
            # --- BoundingBoxData ---
            bbox_data = BoundingBoxData()
            bbox_data.tracker_id = int(tracker_id)
            bbox_data.label = model_names[int(cls)]
            bbox_data.confidence = float(conf)
            bbox_data.xmin = int(box[0])
            bbox_data.ymin = int(box[1])
            bbox_data.xmax = int(box[2])
            bbox_data.ymax = int(box[3])
            bbox_msg.data.append(bbox_data)

            # --- CenterBoxData ---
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
        super().__init__(NODE_NAME)

        # ------------------------------------------------------------------
        # 1. 節點啟動訊息
        # ------------------------------------------------------------------
        self.get_logger().info(f"🔴 [啟動({NODE_VERSION})]: {NODE_NAME} 節點")
        self.get_logger().info(f"🔴 [版本資訊]: YOLO 偵測方框 + 貼上 Vision 計算經緯度")
        self.get_logger().info("------------------------------------------------------")

        # ------------------------------------------------------------------
        # 2. 讀取參數 / 影像暫存區 / ROSBridge 橋接器 / SuperVision 追蹤器 & 標籤器
        # ------------------------------------------------------------------
        self.cfg = YoloVisionConfig.from_node(self)
        self.frame_buffer = FrameBuffer(self.cfg.camera_source, timeout=5.0, retry=1)
        self.rosbridge = RosBridge(self, self.cfg)
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        width, height = self.frame_buffer.get_frame_size()
        self.get_logger().info(f" 📷 Camera  Pixel  : {width}x{height}")
        self.get_logger().info(f" 📷 Camera  URL    : {self.cfg.camera_source}")

        # ------------------------------------------------------------------
        # 3. 開啟 YOLO 推論
        # ------------------------------------------------------------------
        self.yolo = YoloSVEngine(
            self.cfg.model_path, 
            device=self.cfg.device, 
            imgsz=self.cfg.imgsz, 
            conf=self.cfg.conf
        )

        # ------------------------------------------------------------------
        # 4. 開啟 影像流管道
        # ------------------------------------------------------------------
        self.ffmpeg = FFmpegStreamer(
            self.cfg.server_url, 
            fps     = self.cfg.server_fps, 
            bitrate = self.cfg.server_bitrate
        )
        try:
            self.ffmpeg.start(width, height)
        except Exception as e:
            self.get_logger().error(f"ffmpeg 啟動失敗: {e}")

        # ------------------------------------------------------------------
        # 5. 建立多執行序
        # ------------------------------------------------------------------
        self._stop_event = threading.Event()
        self._predict_thread = threading.Thread(
            target=self._predict_loop, name="PredictLoop", daemon=True)
        self._publish_thread = threading.Thread(
            target=self._publish_loop, name="PublishLoop", daemon=True)
        self._result_queue: Queue[Tuple[np.ndarray, sv.Detections]] = Queue(maxsize=1)

        self._predict_thread.start()
        self._publish_thread.start()

        # ------------------------------------------------------------------
        # 6. FPS 計算
        # ------------------------------------------------------------------
        self._frame_count = 0
        self._start_time = time.time()
        self.fps = 0.0

    # --------------------------- 讀取 FrameBuffer 並開始 YOLO ------------------------- #
    def _predict_loop(self) -> None:
        while rclpy.ok() and not self._stop_event.is_set():
            try:
                
                frame = self.frame_buffer.read(timeout=0.5)
                if frame is None:
                    self.get_logger().debug("尚未得到 原始影像流...")
                    continue
                tracked = self.yolo.predict_frame(frame)

                try:
                    self._result_queue.get_nowait()
                except Empty:
                    pass
                self._result_queue.put_nowait((frame, tracked))
                self._frame_count += 1
                elapsed = time.time() - self._start_time
                if elapsed >= 1.0:
                    self.fps = self._frame_count / elapsed
                    self.get_logger().info(f"FPS: {self.fps:.2f}")
                    self._frame_count = 0
                    self._start_time = time.time()

            except Exception as e:
                self.get_logger().error(f"_predict_loop error: {e}")
                time.sleep(0.1)
                continue

    # ------------------------ 發布影像推論結果至 ffmpeg 影像流管道 ----------------------- # 
    def _publish_loop(self) -> None:
        while rclpy.ok() and not self._stop_event.is_set():
            try:
                frame, detections = self._result_queue.get(timeout=1.0)
            except Empty:
                self.get_logger().debug("publish: no result")
                continue

            try:
                # 將 SuperVision 最終推論結果 -> 發布至 ROS2 資訊
                self.rosbridge.publish_detections(detections, self.yolo.model.names)

                # 將 SuperVision 結果 & FPS -> 存在 labels 標籤
                labels = []
                for cls, tracker_id in zip(detections.class_id, detections.tracker_id):
                    name = self.yolo.model.names[int(cls)]
                    target_gps = self.rosbridge.get_target_position(int(tracker_id))
                    if target_gps == (0.0, 0.0):
                        label = f"#{tracker_id} {name} - No GPS Data"
                    else:
                        lat, lon = target_gps
                        label = f"#{tracker_id} {name} - [{lat:.7f}, {lon:.7f}]"
                    labels.append(label)

                # 繪製 方框在畫面上
                annotated = self.box_annotator.annotate(
                    scene=frame.copy(), 
                    detections=detections
                )

                # 繪製標籤ID 在畫面上
                annotated = self.label_annotator.annotate(
                    scene=annotated, 
                    detections=detections, 
                    labels=labels
                )

                # 繪製 FPS 在畫面上
                cv2.putText(
                    annotated, 
                    f"FPS: {self.fps:.2f}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2
                )

                # ------------------------ 左下角顯示各目標 GPS ------------------------ #
                height, width = annotated.shape[:2]

                # 取得目前畫面中的 tracker_id
                tracker_ids = [
                    int(tracker_id)
                    for tracker_id in detections.tracker_id
                ]

                # 取得各目標對應的經緯度
                gps_lines = []

                for tracker_id in tracker_ids:
                    target_gps = self.rosbridge.get_target_position(tracker_id)

                    if target_gps == (0.0, 0.0):
                        continue

                    lat, lon = target_gps

                    gps_lines.append(
                        f"{tracker_id}: [{lat:.7f}, {lon:.7f}]"
                    )

                # 沒有有效 GPS 資料
                if not gps_lines:
                    gps_lines = ["No GPS Data"]

                # 文字設定
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                font_thickness = 2
                font_color = (0, 255, 0)  # 綠色 BGR

                # 左下角位置
                margin_x = 15
                margin_y = 20
                line_height = 30

                # 由下往上計算文字起始位置
                start_y = height - margin_y - (len(gps_lines) - 1) * line_height

                # 繪製各目標的經緯度
                for i, text in enumerate(gps_lines):
                    cv2.putText(
                        annotated,
                        text,
                        (margin_x, start_y + i * line_height),
                        font,
                        font_scale,
                        font_color,
                        font_thickness,
                        cv2.LINE_AA
                    )

                # 將 SuperVision 繪製最終影像寫入 ffmpeg.stdin 管道 & 寫入失敗重器機制
                try:
                    self.ffmpeg.write_frame(annotated)
                except Exception:
                    self.get_logger().warning("FFmpeg 寫入失敗, 嘗試重起")
                    try:
                        w, h = annotated.shape[1], annotated.shape[0]
                        self.ffmpeg.start(w, h)
                    except Exception as e:
                        self.get_logger().error(f"ffmpeg restart failed: {e}")

            except Exception as e:
                self.get_logger().error(f"_publish_loop error: {e}")
                continue

    # --------------------------------- 關閉程式 -------------------------------------- #
    def cleanup(self):
        self._stop_event.set()
        self.frame_buffer.release()
        self.ffmpeg.stop()
        
        if self._predict_thread.is_alive():
            self._predict_thread.join(timeout=1.0)

        if self._publish_thread.is_alive():
            self._publish_thread.join(timeout=1.0)

        super().destroy_node()


# ------------------------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------------------------ #
def main(args=None) -> None:

    rclpy.init(args=args)
    node = YoloVisionNode()
    executor = MultiThreadedExecutor()

    try:
        executor.add_node(node)
        executor.spin()

    except KeyboardInterrupt:
        node.get_logger().info("🟥 收到 Ctrl+C, 正在關閉節點...")

    finally:
        executor.shutdown()
        node.cleanup()

        node.get_logger().info("🟡 rclpy.shutdown() ...")
        rclpy.shutdown()


if __name__ == "__main__":
    main()
