# <div align="center">AESIL - Yolo</div>

## <div align="center">Outline</div>

- [依賴項 (Dependencies)](#dependencies)
- [程式下載 (Downloads)](#downloads)
- [影像串流 (Live Stream)](#live-stream)
- [影像辨識 (AI Detectition)](#yolo)
- [補充說明 (Additional information)](#補充說明)

## <div align="center">Dependencies</div>

> ★ 需要其它功能包依賴 or 送假資料

AESIL-Target (https://github.com/FantasyWilly/AESIL-Target.git)  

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

  ### [ Laser - V1 ] 

  功能導覽 :
  * 啟用 YOLO 影像辨識
  * 啟用 SuperVision 追蹤器
  * 接收 目標經緯度資訊並貼上各項 ID 編號上

  Node :
  * `yolo_vision_node`

  Subscribe Topics :
  * `/target_position`

  Publisher Topics :
  * `/box`
  * `/box_center`

  ---

  ### [ Vision - V1 ]

  功能導覽 :
  * 啟用 YOLO 影像辨識
  * 啟用 SuperVision 追蹤器
  * 接收 目標 ID 不同經緯度資訊並貼上各項 ID 編號上

  Node :
  * `yolo_vision_node`

  Subscribe Topics :
  * `/target_position`

  Publisher Topics :
  * `/box`
  * `/box_center`

  ---

  > ★ 二種方式開啟程式 ( Optional )

  - ROS2 Running - (Optional)

    ```bash
    ros2 run yolo_pkg yolo_laser_node           # 雷射
    ros2 run yolo_pkg yolo_vision_node          # 影像
    ```

  - ROS2 Launch - (Optional)

    ```bash
    ros2 launch yolo_pkg yolo_laser_launch.py   # 雷射
    ros2 launch yolo_pkg yolo_vision_launch.py  # 影像
    ```
    ---

  > ★ Easy Test ( 送出假的經緯度資訊 )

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

## <div align="center">補充說明</div>

  ### [ 影像串流 ] - ffmpeg & Mediamtx

  > ★ 影像畫質降低 or 採用可變幀率傳送至 Mediamtx Server ( 盡量將畫質調為 720P )

  - 降低畫質為 720P

    ```bash
    "-vf \"scale=1280:720\" "           # 加上這行 scale filter
    ```
    ---

  - 採用可變幀率 FPS 傳送

    *Step1. 刪除固定 FPS 傳送指令*
    ```bash
    f"-r {self.fps} -i - "
    ```
    ---

    *Step2. 添加以下指令*
    ```bash
    "-fflags +genpts "                   # 自動 PTS
    "-vsync 0 "                          # passthrough VFR
    "-use_wallclock_as_timestamps 1 "    # RTSP 時間戳
    "-i - "                              # 從 stdin 讀
    ```
    ---