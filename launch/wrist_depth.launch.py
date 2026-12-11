import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    params = os.path.join(get_package_share_directory("mirte_wrist_depth"), "config", "params.yaml")
    backend = LaunchConfiguration("backend")
    pointcloud = LaunchConfiguration("pointcloud")
    # onnxruntime-gpu / ultralytics live in ~/demo_ws/pylibs (the image sets PYTHONNOUSERSITE=1,
    # so pip --user is not seen): put it on the node's path, whatever shell launched this.
    pylibs = os.path.expanduser("~/demo_ws/pylibs")
    pythonpath = os.pathsep.join(p for p in (pylibs, os.environ.get("PYTHONPATH", "")) if p)

    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="wristdepth",
                              choices=["wristdepth", "depth_anything", "yolo26"],
                              description="Depth model: wristdepth (Depth Pro 2 fine-tune) or depth_anything (DA V2 metric indoor)"),
        DeclareLaunchArgument("pointcloud", default_value="false",
                              description="Also publish /wrist_depth/points via depth_image_proc"),

        Node(package="mirte_wrist_depth", executable="depth_node", name="wrist_depth",
             parameters=[params, {"backend": backend}], output="screen",
             additional_env={"PYTHONPATH": pythonpath}),

        ComposableNodeContainer(
            condition=IfCondition(pointcloud),
            name="wrist_depth_pc", namespace="", package="rclcpp_components",
            executable="component_container",
            composable_node_descriptions=[ComposableNode(
                package="depth_image_proc", plugin="depth_image_proc::PointCloudXyzNode",
                remappings=[("image_rect", "/wrist_depth/depth"),
                            ("camera_info", "/wrist_depth/camera_info"),
                            ("points", "/wrist_depth/points")])],
            output="screen"),
    ])