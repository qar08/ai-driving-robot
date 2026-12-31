from setuptools import find_packages, setup

package_name = 'my_mapping'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/map.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jetson',
    maintainer_email='jetson@todo.todo',
    description='robot mapping with gyro and wheel encoder',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'map_node = my_mapping.map_node:main',
            'wheel_node = my_mapping.wheel_node:main',
        ],
    },
)
