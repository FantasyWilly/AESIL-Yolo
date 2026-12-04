#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _yolo.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 依硬體設定載入 NVGPU 或 PiNPU 推論引擎
    • 使用 Supervision 調色盤繪製類別與信心度
    • 純 YOLO 模式預設不啟用 ByteTrack

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 第三方套件
import numpy as np
import supervision as sv

# ROS2 Python API
from rclpy.node import Node

# 專案模組
from yolo_core_pkg.yolo_config import BaseYoloVisionConfig
from yolo_pkg.base_yolo._base_yolo import BaseYoloMode


# ------------------------------------------------------------------------------------ #
# 純 YOLO 推論與標註
# ------------------------------------------------------------------------------------ #
class YoloMode(BaseYoloMode):
    # ---------------------------- 初始化純偵測模式 ---------------------------- #
    def __init__(
        self, 
        node: Node, 
        base_config: BaseYoloVisionConfig
    ) -> None:
        """
        初始化元件與狀態

        args:
            node - ROS2 節點
            base_config - YOLO 基礎與硬體設定
        """

        super().__init__(node, base_config, use_bytetrack=False)

    # ---------------------------- 繪製影像標註 ---------------------------- #
    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """
        繪製影像標註

        args:
            frame - 輸入 BGR 影格
            detections - 偵測或追蹤結果

        returns:
            np.ndarray - 完成標註的 BGR 影像
        """

        # --- 建立類別與信心度標籤 --- #
        labels = [
            f"{self.names[int(cls)]} {confidence:.2f}"
            for cls, confidence in zip(detections.class_id, detections.confidence)
        ]

        # --- 繪製偵測框與標籤 --- #
        image = self.box_annotator.annotate(
            scene=frame.copy(), detections=detections,
        )
        return self.label_annotator.annotate(
            scene=image, detections=detections, labels=labels,
        )

