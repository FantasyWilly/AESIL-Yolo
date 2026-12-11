# <div align="center">AESIL - Yolo</div>

## <div align="center">Outline</div>

- [系統環境 (Environment)](#environment)
- [依賴項 (Dependencies)](#dependencies)
- [程式下載 (Downloads)](#downloads)
- [影像串流伺服器 (Stream Server)](#stream-server)
- [影像辨識 (YOLO)](#yolo)
- [使用說明 (Manual)](#manual)

## <div align="center">Environment</div>

```bash
# ROS2 版本
RO2: humble

# OpenCV & GStreamer
opencv: 4.10.0
GStreamer: 1.20.3

# Python
numpy: 1.26.4

# YOLO & SuperVision
ultralytics: 8.4.215 
supervision: 0.25.1 
```
---


## <div align="center">Dependencies</div>

> ★ 需要其它功能包依賴

AESIL-Vision (https://github.com/FantasyWilly/AESIL-Vision.git)  

> ★ 下載指定 Ultralytics & SuperVision & Numpy

```bash
# 安裝指定版本
python3 -m pip install ultralytics==8.4.215 supervision==0.25.1 numpy==1.26.4

# 安裝最新套件
python3 -m pip install --upgrade ultralytics supervision numpy

# 解除安裝
python3 -m pip uninstall ultralytics supervision numpy -y
```
---

## <div align="center">Downloads</div>

*Step1* - 下載至 ROS2 的工作空間
```bash
cd ~/<your_workspace>/src
git clone https://github.com/FantasyWilly/AESIL-Yolo.git
```
---

*Step2* - 編譯工作空間
```bash
cd ~/<your_workspace>
colcon build
source ~/.bashrc
```
---

## <div align="center">Stream-Server</div>

  ### [ 影像串流 ] - Mediamtx

  `官網連結:` [ Mediamtx 官方 Github  ](https://github.com/bluenviron/mediamtx)  
  `下載連結:` [ Mediamtx 官方 Release ](https://github.com/bluenviron/mediamtx/releases)

  - Linux

    ```bash
    # 建立資料夾
    mkdir -p ~/mediamtx

    # 下載 MediaMTX (範例)
    wget https://github.com/bluenviron/mediamtx/releases/download/v1.21.3/mediamtx_v1.21.3_linux_arm64.tar.gz

    # 解壓縮 (範例)
    tar -xzvf mediamtx_v1.21.3_linux_arm64.tar.gz -C ~/mediam
    ```

    ```bash
    cd ~/mediamtx
    ./mediamtx
    ```

  - Windows

    ```bash
    下載完直接點 .exe 執行檔
    ```

    ---

## <div align="center">YOLO</div>

  > 方法 1

  - *Step1* 將 yolo.launch 複製至 HOME 底下

    ```bash
    cp ~/<your_path>/yolo_pkg/launch/yolo.launch ~/ 
    ```

  - *Step2* 修改 yolo.launch 檔

    ```xml
    <!-- Hardware, Image Source, YOLO Mode -->
    <arg name="hardware"        default="NVGPU"   description="NVGPU, PiNPU"/>
    <arg name="source"          default="v4l2"    description="v4l2, rtsp, udp, shm, pi_mipi"/>
    <arg name="mode"            default="yolo"    description="yolo, yolo_sv"/>

    <!-- Model overrides, empty keeps YAML values (Optional) -->
    <arg name="yolo_model_path" default=""        description="YOLO model path"/>
    <arg name="yolo_conf"       default=""        description="Confidence"/>
    ```
    ---

  - *Step3* 開啟 launch 檔

    ```bash
    ros2 launch yolo.launch
    ```
    ---

  > 方法 2

  - *範例 A* 

    ```bash
    ros2 launch yolo_pkg yolo.launch \
      hardware:=PiNPU \
      source:=pi_mipi \
      mode:=yolo_sv
    ```

  - *範例 B*

    ```bash
    ros2 launch yolo_pkg yolo.launch \
      source:=rtsp \
      source_config:=/<your_path>/source.yaml
    ```
    ---

  > 查看可修改參數

  ```bash
  ros2 launch yolo_pkg yolo.launch --show-args
  ```
  ---

## <div align="center">Manual</div>

  > ★ Architecture - [程式架構](docs/Architecture.md)
 
  ---