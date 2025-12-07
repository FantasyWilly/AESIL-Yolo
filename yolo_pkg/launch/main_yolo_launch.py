# main_yolo_launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.actions import SetEnvironmentVariable
import os

# 各版本 Node 節點名稱 (請替換成正確版本)
NODE_NAME_V1 = "yolo_laser_node"
NODE_NAME_V2 = "yolo_vision_node"

def generate_launch_description():

    pkg = "yolo_pkg"
    share = get_package_share_directory(pkg)
    
    yolo_cfg    = os.path.join(share, "config", "yolo.yaml")
    stream_cfg  = os.path.join(share, "config", "stream.yaml")
    target_cfg  = os.path.join(share, "config", "target.yaml")

    return LaunchDescription([

        SetEnvironmentVariable(name='RCUTILS_COLORIZED_OUTPUT', value='1'),

        Node(
            package=pkg,
            executable="main_yolo_node",
            name=NODE_NAME_V2,
            output="screen",
            parameters=[yolo_cfg, stream_cfg, target_cfg]
        )
    ])
