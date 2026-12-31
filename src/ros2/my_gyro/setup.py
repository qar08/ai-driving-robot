from setuptools import find_packages, setup

package_name = 'my_gyro'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/all.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jetson',
    maintainer_email='jetson@todo.todo',
    description='gyro, pid, graph, drive nodes',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'gyro_node = my_gyro.gyro_node:main',
            'pid_node = my_gyro.pid_node:main',
            'graph_node = my_gyro.graph_node:main',
            'robot_drive_node = my_gyro.robot_drive_node:main',
        ],
    },
)
