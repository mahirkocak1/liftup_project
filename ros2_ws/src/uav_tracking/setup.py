from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'uav_tracking'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Mahir Kocak',
    maintainer_email='mahir@aerostack.local',
    description='ROS 2 visual target tracking and ArduPilot visual servoing package',
    license='MIT',
    entry_points={
        'console_scripts': [
            'tracker_node = uav_tracking.tracker_node:main',
            'follow_target_node = uav_tracking.follow_target_node:main',
            'move_target_node = uav_tracking.move_target_node:main',
        ],
    },
)
