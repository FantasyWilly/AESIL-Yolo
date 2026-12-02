#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : _overlay.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 繪製固定位置的白字與彩色描邊
    • 依實際處理影格數更新 FPS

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
# 固定位置描邊文字繪製
# ------------------------------------------------------------------------------------ #
def draw_outlined_text(
    image: np.ndarray, 
    text: str, *, 
    bottom: bool = False,
    color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    固定位置描邊文字繪製

    args:
        image - 待標註影像, 直接修改原陣列
        text - 顯示文字
        bottom - 是否固定於左下角
        color - 描邊顏色, 使用 BGR 順序

    returns:
        np.ndarray - 完成標註的原影像
    """

    # --- 取得畫面尺寸與文字繪製設定 --- #
    height, width = image.shape[:2]
    margin = 10
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.6
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, 3)
    available = max(1, width - 2 * margin)

    # --- 依畫面寬度縮小過長文字 --- #
    if text_w > available:
        scale *= available / text_w
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, 3)
    x = min(margin, max(0, width - text_w))
    y = max(text_h, height - margin - baseline) if bottom else margin + text_h
    
    # 先畫粗描邊, 再疊上較細的白字.
    cv2.putText(image, text, (x, y), font, scale, color, 4, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return image


# ------------------------------------------------------------------------------------ #
# 實際處理 FPS 標註
# ------------------------------------------------------------------------------------ #
class FPSOverlay:
    # ---------------------------- 初始化元件與狀態 ---------------------------- #
    def __init__(self) -> None:
        self.started: float = time.monotonic()
        self.count: int = 0
        self.fps: float = 0.0

    # ---------------------------- 繪製影像標註 ---------------------------- #
    def annotate(self, image: np.ndarray) -> np.ndarray:
        """
        繪製影像標註

        args:
            image - 待標註影像, 直接修改原陣列

        returns:
            np.ndarray - 完成標註的 BGR 影像
        """

        self.count += 1
        now = time.monotonic()

        # --- 計算實際影格處理率 --- #
        elapsed = now - self.started
        if elapsed >= 1.0:
            self.fps = self.count / elapsed
            self.started, self.count = now, 0
        return draw_outlined_text(image, f"FPS : {self.fps:.1f}")
