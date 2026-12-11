from glob import glob
from setuptools import setup

pkg = "mirte_wrist_depth"
setup(
    name=pkg, version="0.1.0", packages=[pkg],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{pkg}"]),
        (f"share/{pkg}", ["package.xml"]),
        (f"share/{pkg}/launch", glob("launch/*.py")),
        (f"share/{pkg}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        f"depth_node = {pkg}.depth_node:main",
        f"click_depth = {pkg}.click_depth:main",
        f"object_distance = {pkg}.object_distance:main",
    ]},
)