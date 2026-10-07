#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_sv_rtsp.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

功能總覽:
    • 啟用 YOLO 影像辨識
    • 啟用 SuperVision 追蹤器
    • 貼上 Hello World !! 編籤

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
from queue import Queue, Empty

# 第三方套件
import cv2
import numpy as np

import supervision as sv
from ultralytics import YOLO

# ROS 2 Python API
import rclpy
from rclpy.node import Node

# 專案內部模組庫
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
# 定義 YoloSVRtspNode - YOLO 推論 & SuperVision 追蹤器
# ------------------------------------------------------------------------------------ #
class YoloSVRtspNode(Node):
    def __init__(self):
        super().__init__('yolo_sv_node')
        self.declare_parameter('camera_source', 'rtsp://user:user@192.168.168.108:554/cam/realmonitor?channel=1&subtype=0')
        self.declare_parameter('timeout', 5)
        self.declare_parameter('rtsp_server_url', 'rtsp://127.0.0.1:8554/live/stream')
        self.declare_parameter('frame_rate', 25)
        self.declare_parameter('model_path', '/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_pkg/model/YOLOv8/Car_Model.pt')
        self.declare_parameter('device', 'cuda:0')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf_thresh', 0.5)

        self.camera_source = self.get_parameter('camera_source').get_parameter_value().string_value
        self.timeout = self.get_parameter('timeout').get_parameter_value().integer_value
        self.rtsp_server_url = self.get_parameter('rtsp_server_url').get_parameter_value().string_value
        self.frame_rate = self.get_parameter('frame_rate').get_parameter_value().integer_value
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.imgsz = self.get_parameter('imgsz').get_parameter_value().integer_value
        self.conf_thresh = self.get_parameter('conf_thresh').get_parameter_value().double_value

        # FPS
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0.0

        # 載入 YOLO 模型
        self.get_logger().info("正在加載 YOLOv8 模型...")
        self.model = YOLO(self.model_path)
        self.get_logger().info("YOLOv8 模型加載完成")

        # 初始化 supervision 追蹤器
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

        # ROS2 Publisher
        self.box_pub = self.create_publisher(BoundingBox, "/box", 10)
        self.box_center_pub = self.create_publisher(CenterBox, "/box_center", 10)

        # 初始化攝影機
        self.cap = VideoCapture(self.camera_source, self.timeout)
        width, height = self.cap.get_frame_size()
        self.get_logger().info(f"影像尺寸: {width}x{height}")

        # Queue
        self.frame_queue = Queue(maxsize=1)
        self.result_queue: Queue[Tuple[np.ndarray, sv.Detections]] = Queue(maxsize=1)

        # 開子執行緒
        threading.Thread(
            target=self.yolo_predict, 
            name="YoloPredictThread"
        ).start()
        
        threading.Thread(
            target=self.publish_results, 
            name="PublishResultsThread"
        ).start()

        # 啟動 FFmpeg
        self.ffmpeg_process = self.setup_ffmpeg_process(width, height)

    # ---------------------------- FFmpeg 建立推流管道 --------------------------------- #
    def setup_ffmpeg_process(self, width, height):
        ffmpeg_command = (
            "ffmpeg -y -f rawvideo -pix_fmt bgr24 "
            f"-s {width}x{height} "
            f"-r {self.frame_rate} -i - "
            "-c:v libx264 -preset ultrafast -tune zerolatency "
            f"-b:v 4M -bufsize 4M "
            f"-pix_fmt yuv420p -g {self.fps} -an "
            f"-f rtsp {self.rtsp_server_url}"
        )
        self.get_logger().info(f"FFmpeg command: {ffmpeg_command}")

        return subprocess.Popen(
            shlex.split(ffmpeg_command),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

    # ---------------------------------- Yolo 推論 ----------------------------------- # 
    def yolo_predict(self):
        while rclpy.ok():
            try:
                frame = self.cap.read()
                if frame is None:
                    self.get_logger().info("Got empty frame, skipping...")
                    continue

                # 進行 YOLO 推論 (predict)
                results = self.model.predict(
                    source=frame,
                    device=self.device,
                    imgsz=self.imgsz,
                    conf=self.conf_thresh
                )

                # 將 YOLO 結果轉成 Detections
                detections = sv.Detections.from_ultralytics(results[0])
                
                # 更新追蹤器,回傳帶有 tracker_id 的新的 Detections
                tracked_detections = self.tracker.update_with_detections(detections=detections)

                # 把(影像、帶 tracker_id 的偵測結果)放到 Queue
                if not self.result_queue.empty():
                    self.result_queue.get_nowait()
                self.result_queue.put((frame, tracked_detections))

                # 計算並印出 FPS
                self.frame_count += 1
                current_time = time.time()
                elapsed_time = current_time - self.start_time
                if elapsed_time >= 1.0:
                    self.fps = self.frame_count / elapsed_time
                    self.frame_count = 0
                    self.start_time = current_time

            except Exception as e:
                self.get_logger().error(f"yolo_predict 發生錯誤: {e}")
                continue

    # ------------------------ 發布影像推論結果至 ffmpeg 影像流管道 ---------------------- # 
    def publish_results(self):
        while rclpy.ok():
            try:
                frame, detections = self.result_queue.get(timeout=1)
            except Empty:
                self.get_logger().debug("publish: no result")
                continue

            try:
                # 先發布檢測結果
                self.publish_detections(detections, self.model.names)

                # 繪製標註
                labels = [
                    f"#{tracker_id} {self.model.names[int(cls)]} - Hello World!!"
                    for cls, tracker_id
                    in zip(detections.class_id, detections.tracker_id)
                ]

                # 繪製方框
                annotated_frame = self.box_annotator.annotate(
                    scene=frame.copy(),
                    detections=detections
                )
                
                # 繪製 label
                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections,
                    labels=labels
                )

                # 顯示 FPS
                cv2.putText(
                    annotated_frame,
                    f"FPS: {self.fps:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                # 推送到 FFmpeg
                try:
                    self.ffmpeg_process.stdin.write(annotated_frame.tobytes())
                except (BrokenPipeError, IOError) as e:
                    self.get_logger().error(f"FFmpeg 寫入錯誤: {e}, 正在重啟 FFmpeg 進程...")
                    self.ffmpeg_process.stdin.close()
                    self.ffmpeg_process.wait()
                    width, height = annotated_frame.shape[1], annotated_frame.shape[0]
                    self.ffmpeg_process = self.setup_ffmpeg_process(width, height)

            except Exception as e:
                self.get_logger().error(f"publish_results 發生錯誤: {e}")
                continue

    # ----------------------------- 發布推論結果數據至 ROS2 ----------------------------- # 
    def publish_detections(self, detections: sv.Detections, model_names):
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
            bbox_msg.header.stamp = self.get_clock().now().to_msg()
            bbox_msg.data = [bbox_data]
            self.box_pub.publish(bbox_msg)

            x_center = int((box[0] + box[2]) / 2)
            y_center = int((box[1] + box[3]) / 2)
            center_data = CenterBoxData()
            center_data.tracker_id = int(tracker_id)
            center_data.label = model_names[int(cls)]
            center_data.x_center = x_center
            center_data.y_center = y_center

            center_msg = CenterBox()
            center_msg.header.stamp = self.get_clock().now().to_msg()
            center_msg.data = [center_data]
            self.box_center_pub.publish(center_msg)

    # ---------------------------------- 關閉程式 -------------------------------------- #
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
    node = YoloSVRtspNode()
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
