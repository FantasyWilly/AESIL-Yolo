#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_sv_gps_v2.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

版本:
    • [V2]
    • [雷射測距] 將雷射測距經緯度顯示於各項 ID 編號上
    • [儲存影片] 將影像儲存至本地端

功能總覽:
    • 啟用 YOLO 影像辨識
    • 啟用 SuperVision 追蹤器
    • 接收 目標經緯度資訊並貼上畫面上

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import os
import time
import shlex
import threading
import subprocess
from typing import Optional, Tuple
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
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterDescriptor, ParameterType

from sensor_msgs.msg import NavSatFix

# 專案內部模組庫
from yolo_msgs_pkg.msg import BoundingBox, BoundingBoxData, CenterBox, CenterBoxData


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
# VideoSaver: 本地錄影器
# ------------------------------------------------------------------------------------ #
class VideoSaver:
    def __init__(self, output_dir: str = None, prefix: str = "yolo"):
        home = os.path.expanduser("~")
        self.output_dir = output_dir or os.path.join(home, "YOLO-Video")
        self.prefix = prefix
        os.makedirs(self.output_dir, exist_ok=True)
        existing = [f for f in os.listdir(self.output_dir)
                    if f.startswith(f"{self.prefix}_") and f.endswith(".mp4")]
        idxs = []
        for f in existing:
            try:
                num = int(f.replace(f"{self.prefix}_", "").replace(".mp4", ""))
                idxs.append(num)
            except ValueError:
                pass
        next_idx = max(idxs) + 1 if idxs else 1
        self.filename = f"{self.prefix}_{next_idx:02d}.mp4"
        self.filepath = os.path.join(self.output_dir, self.filename)
        self.writer: Optional[cv2.VideoWriter] = None
        self._fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    def start(self, frame_size: Tuple[int, int], fps: int) -> None:
        width, height = frame_size
        self.writer = cv2.VideoWriter(
            self.filepath, self._fourcc, fps, (width, height)
        )

    def write(self, frame: np.ndarray) -> None:
        if self.writer:
            self.writer.write(frame)

    def release(self) -> None:
        if self.writer:
            self.writer.release()
            self.writer = None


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
        self.device = device
        self.imgsz = imgsz
        self.conf = conf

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
        bitrate: str = "8M"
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
                "-pix_fmt yuv420p -g 30 -an "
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

    # ---------------------- 影像流輸入 ffmpeng.stdin 管道內 ---------------------------- #
    def write_frame(self, frame: np.ndarray) -> None:
        """
        將影像流輸入至 ffmpeng.stdin 管道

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

    # ------------------------- 關閉 ffmpeng.stdin 管道-------------------------------- #
    def stop(self) -> None:
        """
        將 ffmpeng.stdin 通道關閉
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

    def __init__(self, node: Node, gps_timeout_sec: float = 1.0):
        self.node = node
        self._gps_lock = threading.Lock()
        self._current_gps: Tuple[float, float] = {}

        # 加上對應時間戳 用於確認資料是否有接收到 or 資料過舊
        self._last_gps_time: Optional[rclpy.time.Time] = None
        self._gps_timeout = rclpy.time.Duration(seconds=gps_timeout_sec)

        # 建立 ROS2 Publisher
        self.box_pub = self.node.create_publisher(
            BoundingBox, 
            "/box", 
            qos_profile_sensor_data
        )
        self.box_center_pub = self.node.create_publisher(
            CenterBox, 
            "/box_center", 
            qos_profile_sensor_data
        )

        # 建立 ROS2 Subscribe
        self.gps_sub = self.node.create_subscription(
            NavSatFix,
            "/target_position",
            self._gps_callback,
            qos_profile_sensor_data
        )

    # ---------------------------- 訂閱 目標經緯度資訊 ---------------------------------- #
    def _gps_callback(self, msg: NavSatFix) -> None:
        lat = round(msg.latitude, 7)
        lon = round(msg.longitude, 7)
        with self._gps_lock:
            self._current_gps= (lat, lon)
            self._last_gps_time = self.node.get_clock().now()

    # ------------------- 發送 [Key] -> (latitude, longitude) ------------------------ #
    def get_gps_for(self, tracker_id: int) -> Tuple[float, float]:
        """
        args:
            • tracker_id - SuperVision ID 標籤 (int)

        returns:
            • lat, lon - 經緯度 (Tuple[float, float]: lat, lon)
        """
        now = self.node.get_clock().now()
        timeout = rclpy.time.Duration(seconds=1.0)

        with self._gps_lock:
            if self._last_gps_time is None:
                return (0.0, 0.0)
            if (now - self._last_gps_time) > timeout:
                return (0.0, 0.0)
            return self._current_gps

    # ----------------- 將 SuperVision 推論結果傳入 ROS2 消息發布 ------------------------ #
    def publish_detections(self, detections: sv.Detections, model_names) -> None:
        for box, cls, conf, tracker_id in zip(
            detections.xyxy,
            detections.class_id,
            detections.confidence,
            detections.tracker_id
        ):
            bbox_data = BoundingBoxData()
            bbox_data.tracker_id = int(tracker_id)
            bbox_data.label = model_names[int(cls)]
            bbox_data.confidence = float(conf)
            bbox_data.xmin = int(box[0])
            bbox_data.ymin = int(box[1])
            bbox_data.xmax = int(box[2])
            bbox_data.ymax = int(box[3])

            bbox_msg = BoundingBox()
            bbox_msg.header.stamp = self.node.get_clock().now().to_msg()
            bbox_msg.data = [bbox_data]
            self.box_pub.publish(bbox_msg)

            x_center = int((box[0] + box[2]) / 2)
            y_center = int((box[1] + box[3]) / 2)
            center_data = CenterBoxData()
            center_data.tracker_id = int(tracker_id)
            center_data.x_center = x_center
            center_data.y_center = y_center

            center_msg = CenterBox()
            center_msg.header.stamp = self.node.get_clock().now().to_msg()
            center_msg.data = [center_data]
            self.box_center_pub.publish(center_msg)


# ------------------------------------------------------------------------------------ #
# 主 Node 組裝所有 component
# ------------------------------------------------------------------------------------ #
class Main(Node):
    def __init__(self):

        # 1. 宣告與讀取參數
        super().__init__('yolo_sv_gps_node')
        self.get_logger().info(" 🔴 [啟動] yolo_sv_gps_node 節點")
        self.get_logger().info("------------------------------------------------------")
        self._declare_parameters()
        self._load_parameters()

        # 2. 創建 FrameBuffer 影像暫存區
        self.frame_buffer = FrameBuffer(self._camera_source, timeout=5.0, retry=1)
        width, height = self.frame_buffer.get_frame_size()
        self.get_logger().info(f" 📷 Camera  Pixel  : {width}x{height}")
        self.get_logger().info(f" 📷 Camera  URL    : {self._camera_source}")

        # 3. 開啟 YOLO 推論
        self.yolo = YoloSVEngine(
            self._model_path, 
            device=self._device, 
            imgsz=self._imgsz, 
            conf=self._conf_thresh
        )

        # 4. 開啟 FFmpegStreamer 影像流管道
        self.ffmpeg = FFmpegStreamer(
            self._rtsp_server_url, 
            fps=self._fps, 
            bitrate=self._ffmpeg_bitrate
        )
        try:
            self.ffmpeg.start(width, height)
        except Exception as e:
            self.get_logger().error(f"ffmpeg 啟動失敗: {e}")

        # 5. 創建錄影資料夾
        self.video_saver = VideoSaver()
        self.video_saver.start((width, height), self._fps)

        # 6. 建立 ROSBridge 橋接器
        self.rosbridge = RosBridge(self)

        # 7. 建立 SuperVision 追蹤器 & 標籤器
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

        # 8. 建立多執行序
        self._stop_event = threading.Event()
        self._predict_thread = threading.Thread(
            target=self._predict_loop, name="PredictLoop", daemon=True)
        self._publish_thread = threading.Thread(
            target=self._publish_loop, name="PublishLoop", daemon=True)
        self._result_queue: Queue[Tuple[np.ndarray, sv.Detections]] = Queue(maxsize=1)

        self._predict_thread.start()
        self._publish_thread.start()

        # 9. FPS 計算
        self._frame_count = 0
        self._start_time = time.time()
        self.fps = 0.0

    # ---------------------------------- 參數宣告 -------------------------------------- #
    def _declare_parameters(self) -> None:
        pd = ParameterDescriptor
        self.declare_parameter(
            "camera_source",
            "rtsp://user:user@192.168.168.108:554/cam/realmonitor?channel=1&subtype=0", 
            pd(type=ParameterType.PARAMETER_STRING)
        )

        self.declare_parameter(
            "rtsp_server_url", 
            "rtsp://127.0.0.1:8554/live/stream", 
            pd(type=ParameterType.PARAMETER_STRING)
        )

        self.declare_parameter(
            "fps", 
            25, 
            pd(type=ParameterType.PARAMETER_INTEGER)
        )

        self.declare_parameter(
            "ffmpeg_bitrate", 
            "8M", 
            pd(type=ParameterType.PARAMETER_STRING)
        )

        self.declare_parameter(
            "model_path", 
            "/home/fantasywilly/weight/Car_Model.pt", 
            pd(type=ParameterType.PARAMETER_STRING)
        )

        self.declare_parameter(
            "device", 
            "cuda:0", 
            pd(type=ParameterType.PARAMETER_STRING)
        )

        self.declare_parameter(
            "imgsz", 
            640, 
            pd(type=ParameterType.PARAMETER_INTEGER)
        )

        self.declare_parameter(
            "conf_thresh", 
            0.5, 
            pd(type=ParameterType.PARAMETER_DOUBLE)
        )

    # ---------------------------------- 讀取參數 -------------------------------------- #
    def _load_parameters(self) -> None:
        self._camera_source = self.get_parameter("camera_source").value
        self._rtsp_server_url = self.get_parameter("rtsp_server_url").value
        self._fps = int(self.get_parameter("fps").value)
        self._ffmpeg_bitrate = self.get_parameter("ffmpeg_bitrate").value
        self._model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self._device = self.get_parameter('device').get_parameter_value().string_value
        self._imgsz = self.get_parameter('imgsz').get_parameter_value().integer_value
        self._conf_thresh = self.get_parameter('conf_thresh').get_parameter_value().double_value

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
            
    # ----------------------- 發布影像推論結果至 FFmpeng 影像流管道 ---------------------- # 
    def _annotate_frame(
        self, frame: np.ndarray, 
        detections: sv.Detections
    ) -> np.ndarray:
        
        # 繪製偵測框
        annotated = self.box_annotator.annotate(scene=frame.copy(), detections=detections)

        # 取得標籤文字清單
        labels = []
        for cls, tracker_id in zip(detections.class_id, detections.tracker_id):
            name = self.yolo.model.names[int(cls)]
            lat, lon = self.rosbridge.get_gps_for(int(tracker_id))
            if (lat, lon) == (0.0, 0.0):
                label = f"#{tracker_id} {name} - No GPS"
            else:
                label = f"#{tracker_id} {name} [{lat:.7f},{lon:.7f}]"
            labels.append(label)

        annotated = self.label_annotator.annotate(
            scene=annotated, detections=detections, labels=labels
        )

        # FPS 計算與繪製
        self._frame_count += 1
        elapsed = time.time() - self._start_time
        if elapsed >= 1.0:
            self.fps = self._frame_count / elapsed
            self._frame_count = 0
            self._start_time = time.time()
        cv2.putText(
            annotated, f"FPS: {self.fps:.2f}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        return annotated

    # ----------------------- 發布影像推論結果至 FFmpeng 影像流管道 ---------------------- # 
    def _publish_loop(self) -> None:
        while rclpy.ok():
            try:
                frame, detections = self._result_queue.get(timeout=1.0)
            except Empty:
                continue

            annotated = self._annotate_frame(frame, detections)

            # 本地錄影
            self.video_saver.write(annotated)

            try:
                self.ffmpeg.write_frame(annotated)
            except Exception:
                self.get_logger().warning("FFmpeg 寫入失敗, 嘗試重起")
                
                try:
                    w, h = annotated.shape[1], annotated.shape[0]
                    self.ffmpeg.start(w, h)
                except Exception as e:
                    self.get_logger().error(f"ffmpeg 重啟失敗: {e}")

        self.video_saver.release()

    # ---------------------------------- 關閉程式 -------------------------------------- #
    def destroy_node(self):
        self._stop_event.set()
        self.frame_buffer.release()
        self.ffmpeg.stop()
        self.video_saver.release()
        if self._predict_thread.is_alive():
            self._predict_thread.join(timeout=1.0)
        if self._publish_thread.is_alive():
            self._publish_thread.join(timeout=1.0)
        super().destroy_node()


# ------------------------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------------------------ #
def main(args=None):
    rclpy.init(args=args)
    node = Main()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        # 等待所有子執行緒結束
        for thread in threading.enumerate():
            if thread is not threading.current_thread():
                thread.join()

if __name__ == "__main__":
    main()
