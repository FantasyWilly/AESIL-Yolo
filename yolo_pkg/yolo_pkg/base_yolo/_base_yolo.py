#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _base_yolo.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 依硬體設定載入 NVGPU 或 PiNPU 推論引擎
    • 共用推論, 標註器與模型資源釋放
    • 定義各模式的影像標註介面

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import time
from abc import ABC, abstractmethod

# ROS2 Python API
from rclpy.node import Node

# 第三方套件
import numpy as np
import supervision as sv

# 專案模組
from yolo_core_pkg.yolo_config import BaseYoloVisionConfig
from yolo_core_pkg.yolo_config import NVGPUYoloVisionConfig, PiNPUYoloVisionConfig
from yolo_core_pkg.yolo_engine import NVGPUYoloSVEngine, PiNPUYoloSVEngine


# ------------------------------------------------------------------------------------ #
# YOLO 共用推論基底
# ------------------------------------------------------------------------------------ #
class BaseYoloMode(ABC):
    engine  : NVGPUYoloSVEngine   | PiNPUYoloSVEngine
    names   : dict[int, str]      | list[str]

    def __init__(
        self, 
        node: Node, 
        base_config: BaseYoloVisionConfig,
        *, use_bytetrack: bool = False
    ) -> None:
        """
        初始化元件與狀態

        args:
            node - ROS2 節點
            base_config - YOLO 基礎與硬體設定
            use_bytetrack - 是否啟用 ByteTrack 追蹤
        """

        # --- 建立共用 Supervision 標註器 --- #
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

        self.tracker = sv.ByteTrack() if use_bytetrack else None
        self.inference_ms: float = 0.0

        cfg: NVGPUYoloVisionConfig | PiNPUYoloVisionConfig

        # --- 依硬體選擇模型設定與推論引擎 --- #
        if base_config.select_model_device == "NVGPU":
            cfg = NVGPUYoloVisionConfig.from_node(node, prefix="nvgpu", overrides=self._yolo_config_overrides(node))
            self.engine = NVGPUYoloSVEngine(
                cfg.yolo_model_path, 
                device=cfg.device, 
                imgsz=cfg.imgsz,
                yolo_conf=cfg.yolo_conf, 
            )
            self.names = self.engine.model.names
        else:
            cfg = PiNPUYoloVisionConfig.from_node(node, prefix="pinpu", overrides=self._yolo_config_overrides(node))
            self.engine = PiNPUYoloSVEngine(
                cfg.yolo_model_path, 
                yolo_conf=cfg.yolo_conf, 
            )
            self.names = self.engine.names

    # ---------------------------- 讀取可選模型覆寫 ---------------------------- #
    @staticmethod
    def _yolo_config_overrides(node: Node) -> dict:
        overrides = {}
        for name in ("yolo_model_path", "yolo_conf"):
            if node.has_parameter(name):
                value = node.get_parameter(name).value
                if value != "":
                    overrides[name] = float(value) if name == "yolo_conf" else value
        return overrides

    # ---------------------------- 執行單幀推論 ---------------------------- #
    def predict(self, frame: np.ndarray) -> sv.Detections:
        """
        執行單幀推論

        args:
            frame - 輸入 BGR 影格

        returns:
            sv.Detections - 推論或追蹤結果
        """

        # --- 計時包含模型前處理, 推論與結果轉換, 不含 ByteTrack --- #
        started = time.perf_counter()
        detections = self.engine.predict_frame(frame)
        self.inference_ms = (time.perf_counter() - started) * 1000.0
        if self.tracker is not None:
            return self.tracker.update_with_detections(detections=detections)
        return detections

    # ---------------------------- 模式專屬影像標註 ---------------------------- #
    @abstractmethod
    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        raise NotImplementedError

    # ---------------------------- 釋放推論資源 ---------------------------- #
    def close(self) -> None:
        close = getattr(self.engine, "close", None)
        if close is not None:
            close()
