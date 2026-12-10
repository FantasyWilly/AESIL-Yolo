from setuptools import find_packages, setup
from pathlib import Path

package_name = 'yolo_core_pkg'

# 添加模型路徑至 install 目錄
model_files = [
    (f'share/{package_name}/{path.parent}', [str(path)])
    for path in Path('model').rglob('*') if path.is_file()
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + model_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='fantasywilly',
    maintainer_email='bc697522h04@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
        ],
    },
)
