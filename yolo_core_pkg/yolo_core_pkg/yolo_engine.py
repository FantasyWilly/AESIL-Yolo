#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_engine.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 

功能總覽:
    • 關於 Yolo 組件的核心程式碼

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import json
from dataclasses import dataclass
from pathlib import Path

# 第三方套件
import cv2
import numpy as np
import supervision as sv
import yaml
from ultralytics import YOLO

# ROS 2 Python API
from rclpy.node import Node
from rclpy.logging import get_logger
from rclpy.qos import qos_profile_sensor_data


# 專案內部模組庫
from yolo_msgs_pkg.msg import BoundingBox, BoundingBoxData
from yolo_msgs_pkg.msg import CenterBox, CenterBoxData


# ------------------------------------------------------------------------------------ #
# YoloVisionConfig
# ------------------------------------------------------------------------------------ #
@dataclass
class YoloVisionConfig:
    """
    適用於 NVIDIA GPU
    YOLO 相關參數設定

    args:
        • model_path        - 模型路徑
        • device            - 運算核心
        • imgsz             - 模型大小
        • conf              - 信心度閥值

        • yolo_topic_prefix - 話題前綴
        • box_topic         - 目標框話題
        • box_center_topic  - 目標框中心話題
    """
    # YOLO 參數
    yolo_model_path: str
    device: str
    imgsz: int
    conf:float

    # ROS 參數
    yolo_topic_prefix: str
    box_topic: str
    box_center_topic: str

    @classmethod
    def from_node(cls, node: Node) -> "YoloVisionConfig":
        # --- 宣告參數 --- #
        node.declare_parameter(
            "yolo_model_path", 
            "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/2026Car.pt"
        )
        node.declare_parameter("device", "cuda:0")
        node.declare_parameter("imgsz", 640)
        node.declare_parameter("conf", 0.2)

        node.declare_parameter("yolo_topic_prefix", "")
        node.declare_parameter("box_topic", "/box")
        node.declare_parameter("box_center_topic", "/box_center")

        # --- 讀取參數 --- #
        yolo_model_path         = node.get_parameter("yolo_model_path").value
        device                  = node.get_parameter("device").value
        imgsz                   = node.get_parameter("imgsz").value
        conf                    = node.get_parameter("conf").value

        yolo_topic_prefix       = node.get_parameter("yolo_topic_prefix").value
        box_suffix              = node.get_parameter("box_topic").value
        box_center_suffix       = node.get_parameter("box_center_topic").value

        # 組合 其它 Topic 資訊 (前綴 + 話題名稱)
        def resolve_topic(prefix: str, suffix: str) -> str:
            p = prefix.rstrip("/")
            s = suffix.lstrip("/")
            return f"{p}/{s}"
        
        box_topic               = resolve_topic(yolo_topic_prefix, box_suffix)
        box_center_topic        = resolve_topic(yolo_topic_prefix, box_center_suffix)

        cfg = cls(
            yolo_model_path     = yolo_model_path,
            device              = device,
            imgsz               = imgsz,
            conf                = conf,

            yolo_topic_prefix   = yolo_topic_prefix,
            box_topic           = box_topic,
            box_center_topic    = box_center_topic,
        )

        log = node.get_logger().info
        log(f"[YAML]: YOLO Config")
        log(f"[Param] yolo_model_path       : {cfg.yolo_model_path}")
        log(f"[Param] device                : {cfg.device}")
        log(f"[Param] imgsz                 : {cfg.imgsz}")
        log(f"[Param] conf                  : {cfg.conf}")
        log(f"[Param] yolo_topic_prefix     : {cfg.yolo_topic_prefix}")
        log(f"[Param] box_topic             : {cfg.box_topic}")
        log(f"[Param] box_center_topic      : {cfg.box_center_topic}")
        log("-------------------------------------------------------------------------")

        return cfg


# ------------------------------------------------------------------------------------ #
# PiYoloVisionConfig
# ------------------------------------------------------------------------------------ #
@dataclass
class PiYoloVisionConfig:
    """
    適用於 NVIDIA GPU
    YOLO 相關參數設定

    args:
        • model_path        - 模型路徑 (.hef 檔 & 資料夾內必須包含 metadata.yaml 檔)
        • conf              - 信心度閥值 (必須大於 metadata.yaml)

        • yolo_topic_prefix - 話題前綴
        • box_topic         - 目標框話題
        • box_center_topic  - 目標框中心話題
    """
    # YOLO 參數
    yolo_model_path     : str
    conf                : float = 0.5

    # ROS 參數
    yolo_topic_prefix   : str = ""
    box_topic           : str = "/box"
    box_center_topic    : str = "/box_center"

    @classmethod
    def from_node(cls, node: Node) -> "YoloVisionConfig":
        # --- 宣告參數 --- #
        node.declare_parameter(
            "yolo_model_path", 
            "/home/pi5/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/Hailo_Car/2026Car.hef"
        )
        node.declare_parameter("conf", 0.25)

        node.declare_parameter("yolo_topic_prefix", "")
        node.declare_parameter("box_topic", "/box")
        node.declare_parameter("box_center_topic", "/box_center")

        # --- 讀取參數 --- #
        yolo_model_path         = node.get_parameter("yolo_model_path").value
        conf                    = node.get_parameter("conf").value

        yolo_topic_prefix       = node.get_parameter("yolo_topic_prefix").value
        box_suffix              = node.get_parameter("box_topic").value
        box_center_suffix       = node.get_parameter("box_center_topic").value

        # 組合 其它 Topic 資訊 (前綴 + 話題名稱)
        def resolve_topic(prefix: str, suffix: str) -> str:
            p = prefix.rstrip("/")
            s = suffix.lstrip("/")
            return f"{p}/{s}"
        
        box_topic               = resolve_topic(yolo_topic_prefix, box_suffix)
        box_center_topic        = resolve_topic(yolo_topic_prefix, box_center_suffix)

        cfg = cls(
            yolo_model_path     = yolo_model_path,
            conf                = conf,

            yolo_topic_prefix   = yolo_topic_prefix,
            box_topic           = box_topic,
            box_center_topic    = box_center_topic,
        )

        log = node.get_logger().info
        log(f"[YAML]: PiYOLO Config")
        log(f"[Param] yolo_model_path       : {cfg.yolo_model_path}")
        log(f"[Param] conf                  : {cfg.conf}")
        log(f"[Param] yolo_topic_prefix     : {cfg.yolo_topic_prefix}")
        log(f"[Param] box_topic             : {cfg.box_topic}")
        log(f"[Param] box_center_topic      : {cfg.box_center_topic}")
        log("-------------------------------------------------------------------------")

        return cfg


# ------------------------------------------------------------------------------------ #
# YOLO 推論 & SuperVision 追蹤器
# ------------------------------------------------------------------------------------ #
class YoloSVEngine:
    """
    適用於 NVIDIA GPU
    載入 YOLO 模型 & Supervison MOT 追蹤器

    args:
        • model_path    - 模型路徑 (.pt or .engine 檔)
        • device        - 運算核心
        • imgsz         - 模型大小
        • conf          - 信心度閥值
    """

    def __init__(
        self, 
        model_path  : str, 
        device      : str = "cuda:0", 
        imgsz       : int = 640, 
        conf        : float = 0.5
    )-> None:
        
        self.model_path = model_path
        self.device     = device
        self.imgsz      = imgsz
        self.conf       = conf

        # 載入 YOLO 模型 & MOT 追蹤器 (SuperVision ByteTrack)
        self.model = YOLO(self.model_path, task="detect")
        self.tracker = sv.ByteTrack()

    # --- 模型推理 --- #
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
# Pi NPU YOLO 推論 & Supervision ByteTrack 追蹤器
# ------------------------------------------------------------------------------------ #
class PiNPUYoloSVEngine:
    """
    適用於 Pi NPU
    載入 YOLO 模型 & Supervison MOT 追蹤器

    args:
        • model_path    - 模型路徑 (.hef)
        • conf          - 信心度門檻
    """

    def __init__(
        self,
        model_path  : str,
        conf        : float = 0.25,
    ) -> None:

        # 載入 Pi Hailo 專用 NPU 套件
        from hailo_platform import (
            HEF,
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        # 取得參數
        model_path: Path = Path(model_path).expanduser().resolve()
        self.conf = conf

        # HEF 輸出只有 class_id ROS 發布與畫面標籤需讀取類別名稱
        with (model_path.parent / "metadata.yaml").open(encoding="utf-8") as stream:
            names = yaml.safe_load(stream)["names"]
        name_items = enumerate(names) if isinstance(names, list) else names.items()
        self.names = {int(class_id): str(name) for class_id, name in name_items}

        # 載入 Hailo HEF 模型 & 初始化 Supervision ByteTrack 追蹤器
        self.hef = HEF(str(model_path))
        self.tracker = sv.ByteTrack()

        # 取得 Hailo HEF 模型 輸入尺寸
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.input_h, self.input_w = self.input_info.shape[:2]

        # 取得 Hailo HEF 模型 NMS 輸出資訊
        outputs = self.hef.get_output_vstream_infos()
        self.output_name = next(
            info.name for info in outputs
            if "nms" in info.name.lower()
        )

        # 建立 HailoRT 管理 NPU 硬體
        self.device = VDevice()
        try:
            # 載入 Hailo HEF 模型 & 使用 PCIe 介面傳輸資料
            params = ConfigureParams.create_from_hef(
                self.hef,
                interface=HailoStreamInterface.PCIe,
            )

            # 根據 HEF & 設定參數 將模型網路配置到 Hailo 裝置
            self.network_group = self.device.configure(
                self.hef, params
            )[0]

            # 設定模型輸入格式
            input_params = InputVStreamParams.make(
                self.network_group,
                format_type=FormatType.UINT8,
            )

            # 設定模型輸出格式
            output_params = OutputVStreamParams.make(
                self.network_group,
                format_type=FormatType.FLOAT32,
            )

            # 建立推論 Pipeline
            self.pipeline = InferVStreams(
                self.network_group,
                input_params,
                output_params,
            )
            self.pipeline.__enter__()
            self.pipeline.set_nms_score_threshold(conf)

            # 啟用 Network Group
            try:
                self.activation = self.network_group.activate(
                    self.network_group.create_params()
                )
                self.activation.__enter__()
            except Exception:
                self.pipeline.__exit__(None, None, None)
                raise

        except Exception:
            self.device.release()
            raise

    # --- 模型前處理 將 RGB888 = NumPy (BGR) -> RGB --- #
    def _preprocess(self, frame):
        h, w = frame.shape[:2]
        ratio = min(self.input_w / w, self.input_h / h)

        new_w = round(w * ratio)
        new_h = round(h * ratio)

        resized = cv2.resize(frame, (new_w, new_h))

        pad_w = self.input_w - new_w
        pad_h = self.input_h - new_h
        left = round(pad_w / 2 - 0.1)
        top = round(pad_h / 2 - 0.1)

        image = cv2.copyMakeBorder(
            resized,
            top,
            pad_h - top,
            left,
            pad_w - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = np.ascontiguousarray(image[None], dtype=np.uint8)
        return batch, ratio, left, top

    # --- Hailo-8L 輸出的 NMS 偵測結果 -> 整理成 Supervision 的 sv.Detections 格式 --- #
    def _postprocess(self, per_class, frame_shape, ratio, left, top):
        boxes, scores, classes = [], [], []
        height, width = frame_shape
        scale = np.array(
            [self.input_w, self.input_h, self.input_w, self.input_h],
            dtype=np.float32,
        )
        padding = np.array([left, top, left, top], dtype=np.float32)
        bounds = np.array([width, height, width, height], dtype=np.float32)

        for class_id, class_detections in enumerate(per_class):
            rows = np.asarray(class_detections, dtype=np.float32).reshape(-1, 5)
            rows = rows[rows[:, 4] >= self.conf]
            if not len(rows):
                continue
            xyxy = (rows[:, [1, 0, 3, 2]] * scale - padding) / ratio
            boxes.append(np.clip(xyxy, 0, bounds))
            scores.append(rows[:, 4])
            classes.append(np.full(len(rows), class_id, dtype=np.int32))

        if not boxes:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=np.concatenate(boxes),
            confidence=np.concatenate(scores),
            class_id=np.concatenate(classes),
        )

    # --- 推論主程式 外部 API --- #
    def predict_frame(self, frame: np.ndarray) -> sv.Detections:
        batch, ratio, left, top = self._preprocess(frame)

        outputs = self.pipeline.infer({
            self.input_info.name: batch,
        })

        detections = self._postprocess(
            outputs[self.output_name][0],
            frame.shape[:2],
            ratio,
            left,
            top,
        )
        return self.tracker.update_with_detections(detections)

    # --- 節點結束釋放資源 --- #
    def close(self) -> None:
        if self.device is None:
            return

        try:
            self.activation.__exit__(None, None, None)
        finally:
            try:
                self.pipeline.__exit__(None, None, None)
            finally:
                self.device.release()
                self.device = None

# ------------------------------------------------------------------------------------ #
# ROS 結果發布
# ------------------------------------------------------------------------------------ #
class YoloROSBridge:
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

    # --- 將 YOLO 結果發布至 ROS ---#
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