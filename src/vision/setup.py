from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'vision'
submodule_model_name = 'vision/yolov11/models'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.launch.py'))),

        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),

        (os.path.join('share', package_name, 'config'), glob('config/*.yaml'))
    ],

    package_data={package_name: ['yolov11/models/best.pt']},
    install_requires=['filterpy==1.4.5', 'setuptools', 'trimesh==4.5.3', 'rtree==1.3.0'],
    zip_safe=True,
    maintainer='nack',
    maintainer_email='simulation@example.invalid',
    description='TODO: Package description',
    license='TODO: License declaration',
    entry_points={
    'console_scripts': [
        'obj_detect = vision.obj_detect:main',
        'det_tf = vision.det_tf:main',
        'point_cloud_processor = vision.point_cloud_processor:main',
        'laser_kill_node = vision.laser_kill_node:main',
        'caterpillar_move = vision.caterpillar_move_node:main',
        ],
    },
)
