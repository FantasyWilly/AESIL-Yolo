#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_rtsp.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

功能總覽:
    • 啟用 YOLO 影像辨識
    • 建立 ffmpeg 影像流通道
    • 接收 推論結果影像送至影像流通道
    • 接收 推論結果數據並發布至 ROS2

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
from typing import Optional
from queue import Queue, Empty

# 第三方套件
import cv2
from ultralytics import YOLO
from ultralytics.engine.results import Results

# ROS 2 Python API
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

# 專案內部模組庫
from yolo_config import CAMERA_SOURCE, TIMEOUT, RTSP_SERVER_URL, FPS
from yolo_config import MODEL_PATH, DEVICE, IMGSZ, CONFIDENCE
from yolo_msgs_pkg.msg import BoundingBox, BoundingBoxData, CenterBox, CenterBoxData


# ------------------------------------------------------------------------------------ #
# VideoCapture 抓取影像流 -> 放置暫存區
# ------------------------------------------------------------------------------------ #
class VideoCapture:
    def __init__(self, camera_source, timeout):
        self.camera_source = camera_source
        self.timeout = timeout
        self.cap: Optional[cv2.VideoCapture] = None
        self.queue = Queue(maxsize=1)
        self.stop_thread = False

        # 嘗試連接相機 RTSP 影像流
        self.cap = self._open_camera_with_timeout(self.timeout)
        if not self.cap:
            raise RuntimeError(f'無法打開 RTSP URL: {self.camera_source} 在 '
                               f'{self.timeout} 秒內')
        
        # 建立並啟動攝影機讀取的子執行緒
        self.thread = threading.Thread(target=self._reader, name="VideoCaptureThread")
        self.thread.daemon = True
        self.thread.start()

    def _open_camera_with_timeout(self, timeout: float) -> Optional[cv2.VideoCapture]:
        container = {'cap': None}

        def target() -> None:
            container['cap'] = cv2.VideoCapture(self.camera_source)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout)

        cap = container.get('cap')
        if cap and cap.isOpened():
            return cap
        return None

    # --------------------------- 取得相機影像 (寬, 高) --------------------------------- #
    def get_frame_size(self):
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    # ----------------------------- 將影像至存至 Queue --------------------------------- # 
    def _reader(self):
        while not self.stop_thread:
            ret, frame = self.cap.read()
            if not ret:
                continue
            
            if not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except Empty:
                    pass
            
            self.queue.put(frame)

    # ----------------------------- 外部調用 Queue 影像 -------------------------------- # 
    def read(self):
        return self.queue.get()

    # -------------------------------- 釋放相機資源 ------------------------------------ # 
    def release(self):
        self.stop_thread = True
        self.thread.join()
        self.cap.release()


# ------------------------------------------------------------------------------------ #
# YoloRtspNode 主程式 (建立影像流通道, )
# ------------------------------------------------------------------------------------ #
class YoloRtspNode(Node):
    def __init__(self):
        super().__init__('yolo_rtsp_node')
        self.camera_source      = CAMERA_SOURCE 
        self.timeout            = TIMEOUT  
        self.rtsp_server_url    = RTSP_SERVER_URL
        self.frame_rate         = FPS

        self.model_path         = MODEL_PATH
        self.conf_thresh        = CONFIDENCE  
        self.device             = DEVICE
        self.imgsz              = IMGSZ
        
        # FPS 計算
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0.0

        # 載入 YOLO Model
        self.get_logger().info("正在加載 YOLOv8 模型...")
        self.model = YOLO(self.model_path)
        self.get_logger().info("YOLOv8 模型加載完成")
        self.get_logger().info("------------------------------------------------------")

        # ROS2 Publishers
        self.box_pub = self.create_publisher(BoundingBox, "/box", 10)
        self.box_center_pub = self.create_publisher(CenterBox, "/box_center", 10)

        # 呼叫 VideoCapture 獲取原始相機影像流
        self.cap = VideoCapture(self.camera_source, self.timeout)
        width, height = self.cap.get_frame_size()
        self.get_logger().info(f"影像尺寸: {width}x{height}")

        # 創建 [尚未處理] &　[AI影像辨識] 暫存區
        self.frame_queue = Queue(maxsize=1)
        self.result_queue = Queue(maxsize=1)

        # 啟動 推論線程 & 發布影像線程
        threading.Thread(target=self.yolo_predict, name="YoloPredictThread").start()
        threading.Thread(target=self.publish_results, name="PublishResultsThread").start()

        # 啟動 FFmpeg 進程, 用於將影像推送到 RTSP 伺服器
        self.ffmpeg_process = self.setup_ffmpeg_process(
            width, height, 
            self.fps, 
            self.rtsp_server_url
        )

    # ---------------------------- 建立 ffmpeg 影像流通道 ------------------------------ # 
    def setup_ffmpeg_process(self, width, height ,fps ,url):
        ffmpeg_command = (
            "ffmpeg -y -f rawvideo -pix_fmt bgr24 "
            f"-s {width}x{height} "
            f"-r {fps} -i - "
            "-c:v libx264 -preset ultrafast -tune zerolatency "
            f"-b:v 4M -bufsize 4M "
            f"-pix_fmt yuv420p -g {self.fps} -an "
            f"-f rtsp {url}"
        )
        return subprocess.Popen(
            shlex.split(ffmpeg_command),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    # ---------------------------------- Yolo 推論 ----------------------------------- # 
    def yolo_predict(self):
        while rclpy.ok():
            frame = self.cap.read()
            if frame is None:
                continue

            if not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except Empty:
                    pass
            self.frame_queue.put(frame)

            # 進行 YOLO 推論 (predict)
            results = self.model.predict(
                source=frame, 
                device=self.device, 
                imgsz=self.imgsz, 
                conf=self.conf_thresh
            )

            # 計算並印出 FPS
            self.frame_count += 1
            current_time = time.time()
            elapsed_time = current_time - self.start_time
            if elapsed_time >= 1.0:
                self.fps = self.frame_count / elapsed_time
                self.frame_count = 0
                self.start_time = current_time

            # 將結果放入 result_queue, 同樣只保留最新一次的結果
            if not self.result_queue.empty():
                try:
                    self.result_queue.get_nowait()
                except Empty:
                    pass
            self.result_queue.put((frame, results))

    # ------------------------ 發布影像推論結果至 ffmpeg 影像流管道 ----------------------- # 
    def publish_results(self):
        while rclpy.ok():
            try:
                frame, results = self.result_queue.get(timeout=1)
            except Empty:
                continue

            # 發布推論結果數據至 ROS2
            self.publish_detections(results)

            # 在影像上繪製 Yolo 推論結果 (標籤, 方框...)
            if results and len(results) > 0:
                annotated_frame = results[0].plot()
            else:
                annotated_frame = frame

            # 在影像左上角顯示 FPS
            cv2.putText(
                annotated_frame, 
                f"FPS: {self.fps:.2f}", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )

            # 把影像資料寫入 FFmpeg stdin,送往 RTSP 伺服器
            try:
                self.ffmpeg_process.stdin.write(annotated_frame.tobytes())
            except (BrokenPipeError, IOError) as e:
                self.get_logger().error(f"FFmpeg 寫入錯誤: {e}, 正在重啟 FFmpeg 進程...")
                self.ffmpeg_process.stdin.close()
                self.ffmpeg_process.wait()
                width, height = annotated_frame.shape[1], annotated_frame.shape[0]
                self.ffmpeg_process = self.setup_ffmpeg_process(
                    width,
                    height,
                    self.frame_rate,
                    self.rtsp_server_url
                )

    # ----------------------------- 發布推論結果數據至 ROS2 ----------------------------- # 
    def publish_detections(self, results:Results):
        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            confidences = r.boxes.conf.cpu().numpy()

            for box, cls, conf in zip(boxes, classes, confidences):
                # BoundingBoxData 訊息
                bbox_data = BoundingBoxData()
                bbox_data.xmin = int(box[0])
                bbox_data.ymin = int(box[1])
                bbox_data.xmax = int(box[2])
                bbox_data.ymax = int(box[3])
                bbox_data.label = self.model.names[int(cls)]
                bbox_data.confidence = float(conf)

                bbox_msg = BoundingBox()
                bbox_msg.header.stamp = self.get_clock().now().to_msg()
                bbox_msg.data = [bbox_data]
                self.box_pub.publish(bbox_msg)

                # CenterBoxData 訊息,計算框的中心點
                x_center = int((box[0] + box[2]) / 2)
                y_center = int((box[1] + box[3]) / 2)
                center_data = CenterBoxData()
                center_data.label = self.model.names[int(cls)]
                center_data.x_center = x_center
                center_data.y_center = y_center

                center_msg = CenterBox()
                center_msg.header.stamp = self.get_clock().now().to_msg()
                center_msg.data = [center_data]
                self.box_center_pub.publish(center_msg)

    # ---------------------------------- 關閉程式程序 --------------------------------- # 
    def destroy_node(self):
        self.cap.release()
        self.ffmpeg_process.stdin.close()
        self.ffmpeg_process.wait()
        super().destroy_node()


# ------------------------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------------------------ #
def main(args=None):
    rclpy.init(args=args)
    node = YoloRtspNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        for thread in threading.enumerate():
            if thread is not threading.current_thread():
                thread.join()


if __name__ == "__main__":
    main()
