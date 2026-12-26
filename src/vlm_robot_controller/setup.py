from setuptools import find_packages, setup

package_name = 'vlm_robot_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vipinchaudhry',
    maintainer_email='vipinchaudhry@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'VLM_robot_controller = vlm_robot_controller.VLM_robot_controller:main',
            'vlm_waypoint_node = vlm_robot_controller.vlm_waypoint_node:main',
            'dwa_node = vlm_robot_controller.dwa_node:main',
            'safety_node = vlm_robot_controller.safety_node:main',
            'data_collection = vlm_robot_controller.data_collection:main',
        ],
    },
)
