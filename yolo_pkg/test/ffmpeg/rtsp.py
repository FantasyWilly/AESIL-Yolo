#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File   : rtsp.py
Author : FantasyWilly   
Email  : bc697522h04@gmail.com  
SPDX-License-Identifier: Apache-2.0 

功能總覽:
    • 初始化影像串流 [源影像串流, 伺服器影像串流]
    • 採用 FFmpeg 推流至伺服器
    • 多線程模式 - [讀取] & [推流] 雙線程 

遵循:
    • Google Python Style Guide (含區段標題)
    • PEP 8 (行寬 ≤ 88, snake_case, 2 空行區段分隔)
"""

# ------------------------------------------------------------------------------------ #
# Imports
# ------------------------------------------------------------------------------------ #
# 標準庫
import shlex
import subprocess
import threading
import time
from queue import Empty, Queue
from typing import Optional

# 第三方套件
import cv2

# 專案內部模組
from ffmpeg_config import CAMERA_SOURCE, RTSP_SERVER_URL, FPS, TIMEOUT


# ------------------------------------------------------------------------------------ #
# RTSPServer
# ------------------------------------------------------------------------------------ #
class RTSPServer:
    """
    將相機 RTSP 推流至 Server

    **初始化流程**
        • 配置(外, 內)置參數
        • 讀取相機影像流
        • 建立 ffmpeg 影像流通道
        • 讀取影像並發布至伺服器
    """

    def __init__(self) -> None:

        # 外置配置參數
        self.camera_source      = CAMERA_SOURCE
        self.rtsp_server_url    = RTSP_SERVER_URL
        self.timeout            = TIMEOUT
        self.fps                = FPS

        # 內置配置參數
        self.stop_flag      : bool = False
        self.frame_queue    : Queue = Queue(maxsize=1)
        self.ffmpeg_process : Optional[subprocess.Popen] = None
        self.capture_thread : Optional[threading.Thread] = None
        self.push_thread    : Optional[threading.Thread] = None

        print(
            "初始化 RTSPServer:\n"
            f"[source]  = {self.camera_source}\n"
            f"[dest]    = {self.rtsp_server_url}\n"
            f"[fps]     = {self.fps}\n"
            f"[timeout] = {self.timeout:.1f}"
        )
        print("------------------------------------------------------------------------")

        # 嘗試連接相機 RTSP 影像流
        self.cap = self._open_camera_with_timeout(self.timeout)
        if not self.cap:
            raise RuntimeError(f'無法打開 RTSP URL: {self.camera_source} 在 '
                               f'{self.timeout} 秒內')
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ---------------------------------- 打開相機 -------------------------------------- # 
    def _open_camera_with_timeout(
            self, 
            timeout: float
        ) -> Optional[cv2.VideoCapture]:

        container: dict = {"cap": None}

        def _connect() -> None:
            container["cap"] = cv2.VideoCapture(self.camera_source)

        thread = threading.Thread(target=_connect, daemon=True)
        thread.start()
        thread.join(timeout)

        cap: Optional[cv2.VideoCapture] = container.get("cap")
        if cap and cap.isOpened():
            return cap
        return None

    # --------------------------------- 啟動多線程 ------------------------------------- # 
    def start(self) -> None:
        if not self.cap:
            print('[ERROR]: 無法打開相機')
            return

        self.ffmpeg_process = self._launch_ffmpeg(
            self.width, self.height,
            self.rtsp_server_url, 
            self.fps)
        self.stop_flag = False

        capture_thread = threading.Thread(
            target=self._reader, name='CaptureThread', daemon=True
        )
        capture_thread.start()

        push_thread = threading.Thread(
            target=self._push_loop, name='PushThread', daemon=True
        )
        push_thread.start()

        print('RTSP to Server started.')

    # --------------------------------- 停止多線程 ------------------------------------- # 
    def stop(self) -> None:
        print("Stopping RTSP to Server...")
        self.stop_flag = True

        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)
        if self.push_thread:
            self.push_thread.join(timeout=2.0)

        if self.cap and self.cap.isOpened():
            self.cap.release()

        if self.ffmpeg_process:
            if self.ffmpeg_process.stdin:
                self.ffmpeg_process.stdin.close()
            try:
                self.ffmpeg_process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                print("FFmpeg process did not terminate in time")

        print("RTSP relay stopped.")

    # ----------------------------- 將影像至存至 Queue --------------------------------- # 
    def _reader(self) -> None:
        while not self.stop_flag:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            if not self.frame_queue.empty():
                try:
                    self.frame_queue.get_nowait()
                except Empty:
                    pass
            self.frame_queue.put(frame)

    # ------------------------ 將影像發至 ffmpeg 影像流管道 ----------------------------- # 
    def _push_loop(self) -> None:
        interval: float = 1.0 / self.fps
        while not self.stop_flag:
            start_time: float = time.time()

            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                try:
                    self.ffmpeg_process.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    print("FFmpeg pipe broken, stopping relay.")
                    self.stop_flag = True
                    break

            elapsed = time.time() - start_time
            if elapsed < interval:
                time.sleep(interval - elapsed)

    # --------------------------- 建立 ffmpeg 影像流通道 ------------------------------- # 
    def _launch_ffmpeg(self, width, height, url: str, fps: int) -> subprocess.Popen:
        cmd = (
            "ffmpeg -y "
            "-f rawvideo "
            "-pix_fmt bgr24 "
            f"-s {width}x{height} "
            f"-r {fps} "
            "-i - "
            "-c:v libx264 "
            "-preset ultrafast "
            "-tune zerolatency "
            "-b:v 2M "
            "-bufsize 2M "
            "-pix_fmt yuv420p "
            f"-g {fps} "
            "-an "
            f"-f rtsp {url}"
        )
        return subprocess.Popen(
            shlex.split(cmd), 
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL
        )


# ------------------------------------------------------------------------------------ #
# Entry point
# ------------------------------------------------------------------------------------ #
def main() -> None:
    relay = RTSPServer()
    relay.start()
    print("Press Ctrl+C to exit.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        relay.stop()


if __name__ == "__main__":
    main()
