import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('uav_tracking')
    default_params = os.path.join(pkg_share, 'config', 'tracking_params.yaml')
    mavros_params = os.path.join(pkg_share, 'config', 'mavros_params.yaml')

    fcu_url_arg = DeclareLaunchArgument('fcu_url', default_value='udp://:14551@')
    fly_arg = DeclareLaunchArgument('fly', default_value='true')
    show_window_arg = DeclareLaunchArgument('show_window', default_value='true')
    move_target_arg = DeclareLaunchArgument('move_target', default_value='false')
    pattern_arg = DeclareLaunchArgument('pattern', default_value='line')

    gz_camera_topic = (
        '/world/tracking_world/model/iris_with_gimbal/model/gimbal/'
        'link/pitch_link/sensor/camera/image'
    )

    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            f'{gz_camera_topic}@sensor_msgs/msg/Image[gz.msgs.Image',
            '/gimbal/cmd_yaw@std_msgs/msg/Float64]gz.msgs.Double',
            '/gimbal/cmd_pitch@std_msgs/msg/Float64]gz.msgs.Double',
            '/world/tracking_world/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
        remappings=[
            (gz_camera_topic, '/camera/image_raw'),
        ],
        output='screen',
    )

    mavros_node = Node(
        package='mavros',
        executable='mavros_node',
        name='mavros',
        parameters=[
            mavros_params,
            {
                'fcu_url': LaunchConfiguration('fcu_url'),
                'use_sim_time': True,
            },
        ],
        output='screen',
    )

    follow_node = Node(
        package='uav_tracking',
        executable='follow_target_node',
        name='follow_target_node',
        parameters=[
            default_params,
            {
                'fly': LaunchConfiguration('fly'),
                'show_window': LaunchConfiguration('show_window'),
                'use_sim_time': True,
            },
        ],
        output='screen',
    )

    move_node = Node(
        package='uav_tracking',
        executable='move_target_node',
        name='move_target_node',
        condition=IfCondition(LaunchConfiguration('move_target')),
        parameters=[{
            'pattern': LaunchConfiguration('pattern'),
            'use_sim_time': True,
        }],
        output='screen',
    )

    return LaunchDescription([
        fcu_url_arg,
        fly_arg,
        show_window_arg,
        move_target_arg,
        pattern_arg,
        gz_bridge,
        mavros_node,
        follow_node,
        move_node,
    ])