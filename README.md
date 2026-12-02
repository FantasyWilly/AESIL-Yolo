# <div align="center">AESIL - Yolo</div>

## <div align="center">Outline</div>

- [依賴項 (Dependencies)](#dependencies)
- [程式下載 (Downloads)](#downloads)
- [影像串流 (Live Stream)](#live-stream)
- [影像辨識 (AI Detectition)](#yolo)
- [補充說明 (Additional information)](#補充說明)

## <div align="center">Dependencies</div>

> ★ 需要其它功能包依賴

AESIL-VIsionCore (https://github.com/FantasyWilly/AESIL-VisionCore.git)  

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

## <div align="center">Live-Stream</div>

  ### [ 影像串流 ] - Mediamtx

  `官網連結:` [ Mediamtx 官方 Github  ](https://github.com/bluenviron/mediamtx)  
  `下載連結:` [ Mediamtx 官方 Release ](https://github.com/bluenviron/mediamtx/releases)

  - Linux

    ```bash
    cd <your_mediamtx_dir>
    ./mediamtx
    ```

  - Windows

    ```bash
    直接點 .exe 執行檔即可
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
    <arg name="hardware"  default="NVGPU"           description="NVGPU, PiNPU"/>
    <arg name="source"    default="v4l2"            description="v4l2, rtsp, udp, shm, pi_mipi"/>
    <arg name="mode"      default="yolo"            description="yolo, yolo_sv, yolo_sv_detect"/>
    <arg name="detect"    default="detect_vision"   description="detect_vision, detect_laser"/>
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
      mode:=yolo_sv_detect \
      detect:=detect_laser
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

## <div align="center">補充說明</div>

  > ★ 測試影像接收經緯度資訊 ( 當 mode = yolo_sv_detect )

  - 終端機輸入 (Bash)

    ```bash
    ros2 topic pub /target_position \
      target_position_msgs_pkg/msg/TargetPosition \
      "{
        vehicle_name: 'ReconnaissanceDrone',
        tracker_id: 1,
        position: {
          header: {
            stamp: {sec: 0, nanosec: 0},
            frame_id: ''
          },
          latitude: 24.1234567,
          longitude: 120.1234567,
          altitude: 10.0
        }
      }" -r 1
    ```
    ---
