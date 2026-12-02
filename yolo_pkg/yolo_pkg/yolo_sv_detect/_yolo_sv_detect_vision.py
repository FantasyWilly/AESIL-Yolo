#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _yolo_sv_detect_vision.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 依 tracker ID 對應視覺偵查位置
    • 將目標經緯度加入追蹤標籤

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 專案模組
from yolo_pkg.yolo_sv_detect._yolo_sv_detect import YoloSVDetectMode


# ------------------------------------------------------------------------------------ #
# 視覺偵查位置標註
# ------------------------------------------------------------------------------------ #
class DetectVisionMode(YoloSVDetectMode):
    def label(self, class_id: int, tracker_id: int) -> str:
        """
        建立目標標籤

        args:
            class_id - 模型類別編號
            tracker_id - 追蹤目標編號

        returns:
            str - 目標標籤
        """
        
        return f"{super().label(class_id, tracker_id)} {self.position_text(tracker_id)}"
