from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'patrol'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py'))),
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nack',
    maintainer_email='simulation@example.invalid',
    description='巡视/消杀编排（底盘开环 + 环绕巡检 + 50mm 对准 + 质量致死）',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'patrol_node = patrol.patrol_node:main',
        ],
    },
)
