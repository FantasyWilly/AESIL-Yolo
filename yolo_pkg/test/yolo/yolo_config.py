#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_config.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0 
"""

# RTSP camera source URL (拉影像流地址) 
CAMERA_SOURCE: str = (
    "rtsp://user:user@192.168.168.108:554/"
    "cam/realmonitor?channel=1&subtype=0"
)

# RTSP server push URL (推影像流伺服器地址)
RTSP_SERVER_URL: str = "rtsp://127.0.0.1:8554/live/stream"

# outgoing stream FPS (輸出至伺服器影像幀數)
FPS: int = 25

# camera open timeout (若在 timeout 時間內未讀取到 Camera 影像流, 報錯)
TIMEOUT: float = 5.0

# model path (Model 路徑)
MODEL_PATH: str = "/home/fantasywilly/camera_ws/src/AESIL-Yolo/yolo_core_pkg/model/YOLOv8/2026Car.pt"

# device (運行設備)
DEVICE: str = "cuda:0"

# import image size (模型推論輸入影像大小)
IMGSZ: int = 640

# confidence (辨識信心度)
CONFIDENCE: float = 0.5