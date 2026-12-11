import os
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from cv_bridge import CvBridge

from mirte_wrist_depth.estimator import DepthAnythingV2, WristDepth, Yolo26Depth, load_session

class WristDepthNode(Node):
    def __init__(self):
        super().__init__("wrist_depth")
        p = self.declare_parameter
        image_topic = p("image_topic", "/gripper_camera/image_raw/compressed").value
        info_topic = p("camera_info_topic", "/gripper_camera/camera_info").value
        self.frame_id = p("frame_id", "gripper_camera_link").value
        self.fx_param = p("fx_px", 0.0).value          # > 0 overrides camera_info
        model_path = os.path.expanduser(p("model_path", "").value)
        hf_repo = p("hf_repo", "christianengel/WristDepth").value
        providers = list(p("providers", ["CUDAExecutionProvider", "CPUExecutionProvider"]).value)

        backend = p("backend", "wristdepth").value
        da_model_id = p("da_model_id", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf").value
        da_input_hw = list(p("da_input_hw", [364, 476]).value)

        yolo_model = os.path.expanduser(p("yolo_model", "~/models/yolo26/yolo26s-depth.pt").value)
        yolo_imgsz = p("yolo_imgsz", 768).value
        yolo_device = p("yolo_device", "0").value
        yolo_half = p("yolo_half", True).value

        if backend == "wristdepth":
            if not os.path.isfile(model_path):
                from huggingface_hub import hf_hub_download
                model_path = hf_hub_download(hf_repo, "onnx/model_fp16.onnx")
            session = load_session(model_path, providers)
            self.get_logger().info(f"wristdepth {model_path}, providers {session.get_providers()}")
            self.model = WristDepth(session)
        elif backend == "depth_anything":
            self.model = DepthAnythingV2(da_model_id, da_input_hw)
            self.get_logger().info(f"depth_anything {da_model_id} on {self.model.device}")
        elif backend == "yolo26":
            self.model = Yolo26Depth(yolo_model, yolo_imgsz, yolo_device, yolo_half)
            self.get_logger().info(f"yolo26 {yolo_model} imgsz={yolo_imgsz}")
        else:
            raise ValueError(f"unknown backend '{backend}' (wristdepth | depth_anything)")
        
        self.bridge = CvBridge()
        self.info = None
        self.latest = None
        self.lock = threading.Lock()
        self.event = threading.Event()

        self.compressed = image_topic.endswith("/compressed")
        msg_type = CompressedImage if self.compressed else Image
        self.create_subscription(msg_type, image_topic, self.on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(Image, "~/depth", 1)
        self.pub_info = self.create_publisher(CameraInfo, "~/camera_info", 1)

        threading.Thread(target=self.worker, daemon=True).start()

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        with self.lock:
            self.latest = msg      # keep only the newest frame
        self.event.set()

    def fx_for(self, width):
        if self.fx_param > 0:
            return self.fx_param
        if self.info is not None and self.info.k[0] > 0:
            return self.info.k[0] * width / self.info.width
        return None

    def worker(self):
        while rclpy.ok():
            self.event.wait()
            self.event.clear()
            with self.lock:
                msg, self.latest = self.latest, None
            if msg is None:
                continue

            if self.compressed:
                bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            else:
                bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            fx = self.fx_for(rgb.shape[1])
            if fx is None and self.model.needs_fx:
                self.get_logger().warn("no fx: set fx_px or publish camera_info",
                                       throttle_duration_sec=5.0)
                continue

            t0 = self.get_clock().now()
            depth = self.model.predict(rgb, fx)
            dt = (self.get_clock().now() - t0).nanoseconds * 1e-9
            self.get_logger().info(f"inference {dt:.2f}s, centre {depth[depth.shape[0]//2, depth.shape[1]//2]:.3f} m",
                                   throttle_duration_sec=2.0)

            out = self.bridge.cv2_to_imgmsg(depth, "32FC1")
            out.header.stamp = msg.header.stamp
            out.header.frame_id = self.frame_id    # driver stamps 'default_cam'
            self.pub_depth.publish(out)

            if self.info is not None:
                info = CameraInfo()
                info.header = out.header
                sx = rgb.shape[1] / self.info.width
                sy = rgb.shape[0] / self.info.height
                info.width, info.height = rgb.shape[1], rgb.shape[0]
                k = list(self.info.k)
                k[0] *= sx; k[2] *= sx; k[4] *= sy; k[5] *= sy
                info.k = k
                info.distortion_model = self.info.distortion_model
                info.d = self.info.d
                info.r = self.info.r
                p_ = list(self.info.p)
                p_[0] *= sx; p_[2] *= sx; p_[5] *= sy; p_[6] *= sy
                info.p = p_
                self.pub_info.publish(info)


def main():
    rclpy.init()
    node = WristDepthNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()