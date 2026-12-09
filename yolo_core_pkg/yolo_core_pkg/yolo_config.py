#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_config.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • YOLO 共用 ROS2 參數設定
    • NVIDIA GPU YOLO 參數設定
    • Raspberry Pi NPU YOLO 參數設定
    • 共用參數宣告, 讀取與驗證
    • 自動組合 ROS2 Topic 名稱

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
from dataclasses import dataclass, fields
from typing import Literal
import math
from pathlib import Path

# ROS2 Python API
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory


# ------------------------------------------------------------------------------------ #
# 模型路徑解析
# ------------------------------------------------------------------------------------ #
def resolve_model_path(value: str) -> str:
    if not value.strip():
        raise ValueError("模型路徑不可為空")
    path = Path(value.strip()).expanduser()
    if path.is_absolute():
        return str(path)
    if len(path.parts) < 2 or path.parts[0] in ("model", ".."):
        raise ValueError("相對模型路徑必須包含套件名稱, 例如 lock_core_pkg/model/vittrack.onnx 或 yolo_core_pkg/model/YOLOv8/Car.pt")
    package, *relative = path.parts
    return str(Path(get_package_share_directory(package)).joinpath(*relative))


# ------------------------------------------------------------------------------------ #
# YOLO 共用參數管理
# ------------------------------------------------------------------------------------ #
class _YoloConfig:

    # ---------------------------- 讀取 ROS2 參數 ---------------------------- #
    @classmethod
    def from_node(cls, node: Node, *, prefix: str = "", overrides: dict | None = None):

        # --- 宣告並讀取 ROS2 參數 --- #
        values = {}
        for field in fields(cls):
            name = f"{prefix}.{field.name}" if prefix else field.name
            node.declare_parameter(name, field.default)
            values[field.name] = node.get_parameter(name).value

        # --- 套用呼叫端明確指定的覆寫 --- #
        if overrides:
            values.update(overrides)

        # --- 建立並驗證設定物件 --- #
        config = cls(**values)
        config.validate()

        # --- 輸出參數設定資訊 --- #
        log = node.get_logger().info

        log(f"[{cls.__name__}]")
        for field in fields(config):
            value = getattr(config, field.name)
            log(f"[Param] {field.name:<22}: {value}")

        log("-------------------------------------------------------------------------")

        return config

    # ---------------------------- 共用參數驗證 ---------------------------- #
    def validate(self) -> None:
        pass


# ------------------------------------------------------------------------------------ #
# YOLO 基礎參數設定
# ------------------------------------------------------------------------------------ #
@dataclass
class BaseYoloVisionConfig(_YoloConfig):
    """
    YOLO 基礎參數設定

    args:
        • select_model_device - YOLO 模型運算裝置 (NVGPU / PiNPU)
        • yolo_topic_prefix   - 話題前綴
        • box_topic           - 目標框話題
        • box_center_topic    - 目標框中心話題
    """

    # --- YOLO 運算裝置 --- #
    select_model_device: Literal["NVGPU", "PiNPU"] = "NVGPU"

    # --- ROS2 參數 --- #
    yolo_topic_prefix: str = ""
    box_topic: str = "/box"
    box_center_topic: str = "/box_center"

    # ---------------------------- 組合 ROS2 Topic ---------------------------- #
    @staticmethod
    def _resolve_topic(prefix: str, suffix: str) -> str:

        # --- 移除多餘斜線與空白 --- #
        prefix = prefix.strip().strip("/")
        suffix = suffix.strip().strip("/")

        if not suffix:
            raise ValueError("Topic 名稱不可為空")

        # --- 組合話題前綴與名稱 --- #
        if prefix:
            return f"/{prefix}/{suffix}"

        return f"/{suffix}"

    # ---------------------------- 驗證基礎參數 ---------------------------- #
    def validate(self) -> None:
        super().validate()

        # --- 驗證 YOLO 模型運算裝置 --- #
        if self.select_model_device not in ("NVGPU", "PiNPU"):
            raise ValueError(
                "select_model_device 必須為 NVGPU 或 PiNPU"
            )

        # --- 組合 ROS2 Topic 名稱 --- #
        self.yolo_topic_prefix = self.yolo_topic_prefix.strip()

        self.box_topic = self._resolve_topic(
            self.yolo_topic_prefix,
            self.box_topic,
        )

        self.box_center_topic = self._resolve_topic(
            self.yolo_topic_prefix,
            self.box_center_topic,
        )


# ------------------------------------------------------------------------------------ #
# NVIDIA GPU YOLO 參數設定
# ------------------------------------------------------------------------------------ #
@dataclass
class NVGPUYoloVisionConfig(_YoloConfig):
    """
    適用於 NVIDIA GPU 的 YOLO 參數設定

    args:
        • yolo_model_path - YOLO 模型路徑 (.pt)
        • device          - GPU 運算裝置
        • imgsz           - 模型輸入影像尺寸
        • yolo_conf       - 信心度閾值
    """

    # --- YOLO 參數 --- #
    yolo_model_path: str = (
        "~/camera_ws/src/AESIL-Yolo/"
        "yolo_core_pkg/model/YOLOv8/Car.pt"
    )
    device: str = "cuda:0"
    imgsz: int = 640
    yolo_conf: float = 0.25

    # ---------------------------- 驗證 NVIDIA GPU 參數 ---------------------------- #
    def validate(self) -> None:
        super().validate()

        # --- 驗證 YOLO 模型路徑 --- #
        self.yolo_model_path = self.yolo_model_path.strip()

        if not self.yolo_model_path:
            raise ValueError("yolo_model_path 不可為空")

        self.yolo_model_path = resolve_model_path(self.yolo_model_path)

        # --- 驗證 GPU 運算裝置 --- #
        self.device = self.device.strip()

        if not self.device:
            raise ValueError("device 不可為空")

        # --- 驗證模型輸入影像尺寸 --- #
        if type(self.imgsz) is not int or self.imgsz <= 0:
            raise ValueError("imgsz 必須為正整數")

        # --- 驗證信心度閾值 --- #
        if (isinstance(self.yolo_conf, bool)
                or not isinstance(self.yolo_conf, (int, float))
                or not math.isfinite(self.yolo_conf)
                or not 0.0 <= self.yolo_conf <= 1.0):
            raise ValueError("yolo_conf 必須介於 0.0 到 1.0")


# ------------------------------------------------------------------------------------ #
# Raspberry Pi NPU YOLO 參數設定
# ------------------------------------------------------------------------------------ #
@dataclass
class PiNPUYoloVisionConfig(_YoloConfig):
    """
    適用於 Raspberry Pi Hailo NPU 的 YOLO 參數設定

    args:
        • yolo_model_path - YOLO 模型路徑 (.hef) & 模型資料夾內須包含 metadata.yaml
        • yolo_conf       - 信心度閾值
    """

    # --- YOLO 參數 --- #
    yolo_model_path: str = (
        "~/camera_ws/src/AESIL-Yolo/"
        "yolo_core_pkg/model/Hailo_Car/2026Car.hef"
    )
    yolo_conf: float = 0.25

    # ---------------------------- 驗證 Raspberry Pi NPU 參數 ---------------------------- #
    def validate(self) -> None:
        super().validate()

        # --- 驗證 Hailo 模型路徑 --- #
        self.yolo_model_path = self.yolo_model_path.strip()

        if not self.yolo_model_path.lower().endswith(".hef"):
            raise ValueError("Hailo YOLO 模型必須為 .hef 檔案")

        self.yolo_model_path = resolve_model_path(self.yolo_model_path)

        # --- 驗證信心度閾值 --- #
        if (isinstance(self.yolo_conf, bool)
                or not isinstance(self.yolo_conf, (int, float))
                or not math.isfinite(self.yolo_conf)
                or not 0.0 <= self.yolo_conf <= 1.0):
            raise ValueError("yolo_conf 必須介於 0.0 到 1.0")
        