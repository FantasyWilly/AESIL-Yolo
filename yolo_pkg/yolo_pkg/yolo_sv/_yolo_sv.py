#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _yolo_sv.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 啟用 YOLO 推論與 Supervision ByteTrack
    • 繪製目標框、追蹤 ID 與類別標籤

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# ROS2 Python API
from rclpy.node import Node

# 第三方套件
import supervision as sv
import numpy as np

# 專案模組
from yolo_core_pkg.yolo_config import BaseYoloVisionConfig
from yolo_pkg.yolo._yolo import YoloMode


# ------------------------------------------------------------------------------------ #
# YOLO 與 Supervision 追蹤模式
# ------------------------------------------------------------------------------------ #
class YoloSVMode(YoloMode):
    # ---------------------------- 初始化元件與狀態 ---------------------------- #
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

        # --- 初始化 --- #
        super().__init__(node, base_config, use_tracking = True)

    # ---------------------------- 建立目標標籤 ---------------------------- #
    def label(self, class_id: int, tracker_id: int) -> str:
        """
        建立目標標籤

        args:
            class_id - 模型類別編號
            tracker_id - 追蹤目標編號

        returns:
            str - 目標標籤
        """

        return f"#{tracker_id} {self.names[int(class_id)]}"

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

        ids = detections.tracker_id
        labels = [self.label(cls, int(tid)) for cls, tid in
                  zip(detections.class_id, ids)] if ids is not None else []
        
        image = self.box_annotator.annotate(scene=frame.copy(), detections=detections)

        return self.label_annotator.annotate(
            scene       = image, 
            detections  = detections, 
            labels      = labels,
        )
