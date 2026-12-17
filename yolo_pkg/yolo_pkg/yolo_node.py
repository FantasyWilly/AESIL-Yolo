#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File    : yolo_node.py
Author  : FantasyWilly
Email   : bc697522h04@gmail.com
SPDX-License-Identifier: Apache-2.0

功能總覽:
    • 統一讀取影像來源, YOLO 模式與硬體設定
    • 整合 FrameBuffer, 推論模式與 ROS2 偵測結果發布
    • 將標註影像與接收時間戳記傳遞至 MediaMTX
    • 統一管理模型, 影像來源與串流資源

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Import
# ------------------------------------------------------------------------------------ #
# 標準庫
from typing import cast
from contextlib import ExitStack
from importlib import import_module

# ROS2 Python API
import rclpy
from rclpy.node import Node

# 專案模組
from vision_core_pkg.framebuffer import BaseFrameBuffer
from vision_core_pkg.framebuffer_factory import FrameBufferFactory
from vision_core_pkg.streaming import StreamingConfig, GStreamerInit, GStreamerStreamingOutput

from yolo_core_pkg.yolo_config import BaseYoloVisionConfig
from yolo_core_pkg.yolo_engine import YoloROSBridge

from yolo_pkg.base_yolo._base_yolo import BaseYoloMode
from yolo_pkg.base_yolo._overlay import YoloOverlay


# ------------------------------------------------------------------------------------ #
# 選擇 YOLO 處理模式
# ------------------------------------------------------------------------------------ #
def mode_class(mode: str) -> type[BaseYoloMode]:
    """
    選擇 YOLO 處理模式

    args:
        mode - yolo / yolo_sv

    returns:
        type - 對應的模式類別
    """

    # yolo
    if mode == "yolo":
        module, name = "yolo._yolo", "YoloMode"

    # yolo_sv
    elif mode == "yolo_sv":
        module, name = "yolo_sv._yolo_sv", "YoloSVMode"

    else:
        raise ValueError("mode 必須為 yolo 或 yolo_sv")
    return cast("type[BaseYoloMode]", getattr(import_module(f"yolo_pkg.{module}"), name))


# ------------------------------------------------------------------------------------ #
# YOLO 共用 ROS2 節點
# ------------------------------------------------------------------------------------ #
class YoloNode(Node):
    # ---------------------------- 初始化元件與狀態 ---------------------------- #
    def __init__(self, node_name: str = "yolo_node") -> None:
        super().__init__(node_name)
        self.resources = ExitStack()

        try:
            # --- 初始化 GStreamer --- #
            GStreamerInit.check_gstreamer()

            self.get_logger().info(
                f"GStreamer: {GStreamerInit.get_gstreamer_version()}"
            )

            # --- 宣告影像來源參數 --- #
            self.declare_parameter("source_type", "v4l2")

            # --- 讀取參數並選擇處理模式 --- #
            source_type     = self.get_parameter("source_type").value
            selected_mode   = self.select_mode()

            # --- CLI 常用參數覆寫, 空字串保留硬體 YAML 設定 --- #
            self.declare_parameter("yolo_model_path", "")
            self.declare_parameter("yolo_conf", "")

            # --- 載入影像來源與 YOLO 基礎設定 --- #
            source_cfg  = FrameBufferFactory.get_config(source_type).from_node(self)
            yolo_cfg    = BaseYoloVisionConfig.from_node(self)

            # --- 建立推論模式並註冊資源釋放 --- #
            self.processor: BaseYoloMode = selected_mode(self, yolo_cfg)
            self.resources.callback(self.processor.close)

            # --- 載入串流設定並驗證輸出網址 --- #
            stream_cfg  = StreamingConfig.from_node(self)
            if getattr(source_cfg, "src_url", None) == stream_cfg.server_url:
                raise ValueError("RTSP 輸入與輸出網址不可相同")

            # --- 建立 FrameBuffer 影像來源 --- #
            self.source: BaseFrameBuffer = FrameBufferFactory.create(
                source_type, **source_cfg.to_kwargs(),
            )
            self.resources.callback(self.source.release)

            # --- 建立 MediaMTX 串流輸出 --- #
            self.output = GStreamerStreamingOutput(
                server_url      =   stream_cfg.server_url, 
                server_fps      =   stream_cfg.server_fps,
                server_bitrate  =   stream_cfg.server_bitrate,
            )
            self.resources.callback(self.output.close)

            # --- 發布消息至 ROS2 --- #
            self.bridge = YoloROSBridge(self, yolo_cfg)

            # --- 初始化 FPS 標註與處理計時器 --- #
            self.overlay = YoloOverlay()
            self.timer = self.create_timer(0.01, self.process_frame)
            self.get_logger().info(
                f"source = {source_type}, "
                f"hardware = {yolo_cfg.select_model_device}, "
                f"mode = {selected_mode.__name__}")
            
        except BaseException:
            try:
                self.resources.close()
            finally:
                super().destroy_node()
            raise

    # ---------------------------- 選擇處理模式 ---------------------------- #
    def select_mode(self) -> type[BaseYoloMode]:
        self.declare_parameter("mode", "yolo")
        return mode_class(self.get_parameter("mode").value)

    # ---------------------------- 讀取影格並發布推論結果 ---------------------------- #
    def process_frame(self) -> None:
        # --- 讀取最新影格與接收時間戳記 --- #
        sample = self.source.read_with_timestamp(timeout=0.0)
        if sample is None:
            return
        frame, received_ns = sample

        # --- 執行推論並發布 ROS2 偵測結果 --- #
        detections = self.processor.predict(frame)
        self.bridge.publish_detections(detections, self.processor.names)

        # --- 繪製模式標註與 FPS --- #
        image = self.processor.annotate(frame, detections)
        self.overlay.annotate(image, self.processor.inference_ms)

        # --- 傳送影像並保留接收時間戳記 --- #
        self.output.submit(image, received_ns=received_ns)

    # ---------------------------- 停止節點並釋放資源 ---------------------------- #
    def destroy_node(self) -> None:
        self.timer.cancel()
        try:
            self.resources.close()
        finally:
            super().destroy_node()


# ------------------------------------------------------------------------------------ #
# ROS2 節點執行入口
# ------------------------------------------------------------------------------------ #
def run_node(node_class: type[YoloNode], args: list[str] | None = None) -> None:

    rclpy.init(args=args)
    node: YoloNode | None = None
    try:
        node = node_class()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(args: list[str] | None = None) -> None:
    run_node(YoloNode, args)


if __name__ == "__main__":
    main()
