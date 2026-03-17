"""
up_scan_map_builder.launch.py

slam_toolbox（/low_scan 側）と同時に起動することを想定したランチファイル。
slam_toolbox は別途起動済みで map→odom TF を配信していることが前提。
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_dir = get_package_share_directory('up_scan_map_builder')
    default_params = os.path.join(pkg_dir, 'config', 'map_builder_params.yaml')

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='rosbag 再生時は true に設定する',
    )
    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=default_params,
        description='パラメータ yaml ファイルのパス',
    )

    node = Node(
        package='up_scan_map_builder',
        executable='up_scan_map_builder',
        name='up_scan_map_builder',
        output='screen',
        parameters=[
            LaunchConfiguration('params_file'),
            {'use_sim_time': LaunchConfiguration('use_sim_time')},
        ],
    )

    return LaunchDescription([
        use_sim_time_arg,
        params_file_arg,
        node,
    ])
