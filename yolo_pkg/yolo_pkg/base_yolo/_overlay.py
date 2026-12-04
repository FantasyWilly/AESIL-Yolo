#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _overlay.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 在左上角以白字黑邊顯示 FPS 與推論耗時
    • 每 0.5 秒更新 FPS 與平均推論耗時

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
import time

# 第三方套件
import numpy as np
import cv2


# ------------------------------------------------------------------------------------ #
# FPS 與推論耗時標註
# ------------------------------------------------------------------------------------ #
class YoloOverlay:
    # ---------------------------- 初始化元件與狀態 ---------------------------- #
    def __init__(self) -> None:
        self.started: float = time.monotonic()
        self.count: int = 0
        self.fps: float = 0.0
        self.inference_ms: float = 0.0
        self.inference_total_ms: float = 0.0

    # ---------------------------- 繪製影像標註 ---------------------------- #
    def annotate(self, image: np.ndarray, inference_ms: float) -> np.ndarray:
        """
        繪製影像標註

        args:
            image - 待標註影像, 直接修改原陣列
            inference_ms - 模型處理耗時 (ms), 不含追蹤與繪圖

        returns:
            np.ndarray - 完成標註的 BGR 影像
        """

        self.count += 1
        self.inference_total_ms += inference_ms
        now = time.monotonic()

        # --- 每 0.5 秒更新顯示值, 區間內保持不變 --- #
        elapsed = now - self.started
        if elapsed >= 0.5:
            self.fps = self.count / elapsed
            self.inference_ms = self.inference_total_ms / self.count
            self.inference_total_ms = 0.0
            self.started, self.count = now, 0

        # --- 建立影像處理資訊 --- #
        status = (
            f"FPS: {self.fps:.1f}",
            f"Inference: {self.inference_ms:.1f} ms",
        )

        # --- 繪製白字與黑色描邊 --- #
        for index, text in enumerate(status):
            position = (10, 30 + index * 28)
            cv2.putText(
                image, text, position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 4, cv2.LINE_AA,
            )
            cv2.putText(
                image, text, position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )

        return image
