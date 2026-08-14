from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'automodelcar'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'meshes'), glob('meshes/*.stl')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='geovani',
    maintainer_email='geovaniajaja@gmail.com',
    description='AutoModelCar — TMR y RoboUAQ 2026',
    license='MIT',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'camera_node             = automodelcar.camera_node:main',
            'lane_detector_node      = automodelcar.lane_detector_node:main',
            'obstacle_detector_node  = automodelcar.obstacle_detector_node:main',
            'sign_detector_node      = automodelcar.sign_detector_node:main',
            'odom_node               = automodelcar.odom_node:main',
            'nav_controller_node     = automodelcar.nav_controller_node:main',
        ],
    },
)