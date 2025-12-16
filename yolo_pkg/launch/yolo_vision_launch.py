# yolo_vision_launch.py
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.actions import SetEnvironmentVariable
import os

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
            executable="yolo_vision_node",
            name="yolo_vision_node",
            output="screen",
            parameters=[yolo_cfg, stream_cfg, target_cfg]
        )
    ])
