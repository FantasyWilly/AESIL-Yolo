#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _yolo_sv_detect_laser.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 使用最新一筆雷射偵查位置
    • 於左下角以白字紫邊顯示雷射座標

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

# 專案模組
from yolo_pkg.yolo._overlay import draw_outlined_text
from yolo_pkg.yolo_sv_detect._yolo_sv_detect import YoloSVDetectMode


# ------------------------------------------------------------------------------------ #
# 雷射偵查位置標註
# ------------------------------------------------------------------------------------ #
class DetectLaserMode(YoloSVDetectMode):
    def key(self, tracker_id: int) -> int | str:
        """
        取得位置快取索引

        args:
            tracker_id - 追蹤目標編號

        returns:
            int 或 str - 位置快取索引
        """

        return "laser"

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
        
        image = super().annotate(frame, detections)
        draw_outlined_text(
            image, 
            f"Laser: {self.position_text(0)}",
            bottom=True, 
            color=sv.ColorPalette.DEFAULT.by_idx(0).as_bgr())
        
        return image
