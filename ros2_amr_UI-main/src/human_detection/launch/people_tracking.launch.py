"""
Tracking + cử chỉ (gesture_node) và quỹ đạo + nguy cơ va chạm (trajectory_node).

    ros2 launch human_detection people_tracking.launch.py
    ros2 launch human_detection people_tracking.launch.py odom_topic:=/ten_topic cam_pitch_deg:=5.0
    ros2 launch human_detection people_tracking.launch.py odom_topic:=none     # không có odom: robot PHẢI đứng yên

Tham số không ghi thì lấy từ config/trajectory_params.yaml, config/gesture_params.yaml.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAM_ARGS = {
    'cam_x': 'camera cách tâm robot (base_link) về phía trước (m)',
    'cam_y': 'camera lệch sang trái (m)',
    'cam_z': 'camera cao hơn base_link (m)',
    'cam_yaw_deg': 'camera quay sang trái (độ)',
    'cam_pitch_deg': 'camera cúi xuống (độ)',
}


def setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    cfg = os.path.join(get_package_share_directory('human_detection'), 'config')
    gesture = {}
    trajectory = {name: float(arg(name)) for name in CAM_ARGS if arg(name)}
    if arg('odom_topic'):       # gesture_node cũng cần odom, để bật/tắt bù chuyển động camera
        topic = '' if arg('odom_topic').lower() == 'none' else arg('odom_topic')
        gesture['odom_topic'] = trajectory['odom_topic'] = topic

    def node(name, yaml_file, override):
        return Node(package='human_detection', executable=name, name=name, output='screen',
                    parameters=[os.path.join(cfg, yaml_file)] + ([override] if override else []))

    return [node('gesture_node', 'gesture_params.yaml', gesture),
            node('trajectory_node', 'trajectory_params.yaml', trajectory)]


def generate_launch_description():
    args = [DeclareLaunchArgument('odom_topic', default_value='',
                                  description='topic nav_msgs/Odometry; none = không dùng odom; trống = theo yaml')]
    args += [DeclareLaunchArgument(k, default_value='', description=v + '; trống = theo yaml')
             for k, v in CAM_ARGS.items()]
    return LaunchDescription(args + [OpaqueFunction(function=setup)])
