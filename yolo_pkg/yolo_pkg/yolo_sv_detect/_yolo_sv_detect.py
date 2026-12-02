#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _yolo_sv_detect.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 訂閱 ROS2 TargetPosition 偵查結果
    • 快取有效經緯度並清除逾時資料
    • 提供視覺與雷射模式共用的位置文字

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import math
import time

# ROS2 Python API
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

# 專案模組
from yolo_core_pkg.yolo_config import BaseYoloVisionConfig
from target_position_msgs_pkg.msg import TargetPosition
from yolo_pkg.yolo_sv._yolo_sv import YoloSVMode


# ------------------------------------------------------------------------------------ #
# ROS2 偵查結果接收與快取
# ------------------------------------------------------------------------------------ #
class YoloSVDetectMode(YoloSVMode):
    # ---------------------------- 初始化元件與狀態 ---------------------------- #
    def __init__(self, node: Node, base_config: BaseYoloVisionConfig) -> None:
        """
        初始化元件與狀態

        args:
            node - ROS2 節點
            base_config - YOLO 基礎與硬體設定
        """

        # --- 初始化 --- #
        super().__init__(node, base_config)

        # --- 宣告偵查結果訂閱參數 --- #
        node.declare_parameter("target_topic", "/target_position")
        node.declare_parameter("target_timeout", 1.0)

        self.timeout = node.get_parameter("target_timeout").value
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("target_timeout 必須為有限正數")
        
        self.positions: dict[int | str, tuple[float, float, float]] = {}

        # --- 訂閱 TargetPosition 偵查結果 --- #
        self.subscription = node.create_subscription(
            TargetPosition, 
            node.get_parameter("target_topic").value,
            self.receive, 
            qos_profile_sensor_data,
        )

    # ---------------------------- 取得位置快取索引 ---------------------------- #
    def key(self, tracker_id: int) -> int | str:
        """
        取得位置快取索引

        args:
            tracker_id - 追蹤目標編號

        returns:
            int 或 str - 位置快取索引
        """

        return int(tracker_id)

    # ---------------------------- 清除逾時偵查資料 ---------------------------- #
    def prune(self) -> None:
        cutoff = time.monotonic() - self.timeout
        self.positions = {key: value for key, value in self.positions.items()
                          if value[2] >= cutoff}

    # ---------------------------- 接收與驗證偵查結果 ---------------------------- #
    def receive(self, msg: TargetPosition) -> None:
        """
        接收與驗證偵查結果

        args:
            msg - TargetPosition 偵查訊息
        """

        # --- 依接收時間清除逾時資料 --- #
        self.prune()

        # --- 讀取並驗證經緯度範圍 --- #
        lat, lon = msg.position.latitude, msg.position.longitude
        key = self.key(msg.tracker_id)
        if not (math.isfinite(lat) and math.isfinite(lon)
                and -90 <= lat <= 90 and -180 <= lon <= 180):
            self.positions.pop(key, None)
            return
        
        # --- 更新目標位置與接收時間 --- #
        self.positions[key] = (lat, lon, time.monotonic())

    # ---------------------------- 取得目標位置文字 ---------------------------- #
    def position_text(self, tracker_id: int) -> str:
        """
        取得目標位置文字

        args:
            tracker_id - 追蹤目標編號

        returns:
            str - 經緯度文字或 No GPS Data
        """

        # --- 依接收時間清除逾時資料 --- #
        self.prune()

        # --- 未接收 GPS 資料顯示 --- #
        value = self.positions.get(self.key(tracker_id))
        if value is None:
            return "No GPS Data"
        
        return f"[{value[0]:.7f}, {value[1]:.7f}]"
