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
        # Gripper camera intrinsics at calib_width; fx_px > 0 overrides camera_info. The node
        # publishes them as ~/camera_info, which click_depth and object_distance read.
        self.calib = tuple(float(p(n, 0.0).value) for n in ("fx_px", "fy_px", "cx_px", "cy_px"))
        self.calib_width = int(p("calib_width", 0).value)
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

    def intrinsics(self, width, height):
        """(fx, fy, cx, cy) in pixels at this image size, or None if unknown."""
        fx, fy, cx, cy = self.calib
        if fx > 0:
            s = width / self.calib_width if self.calib_width > 0 else 1.0
            return (fx * s, (fy or fx) * s,
                    cx * s if cx > 0 else width / 2, cy * s if cy > 0 else height / 2)
        if self.info is not None and self.info.k[0] > 0:
            sx, sy = width / self.info.width, height / self.info.height
            k = self.info.k
            return k[0] * sx, k[4] * sy, k[2] * sx, k[5] * sy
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

            h, w = rgb.shape[:2]
            intr = self.intrinsics(w, h)
            fx = intr[0] if intr is not None else None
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

            if intr is not None:
                fx, fy, cx, cy = intr
                info = CameraInfo()
                info.header = out.header
                info.width, info.height = w, h
                info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
                info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
                if self.info is not None:
                    info.distortion_model, info.d = self.info.distortion_model, self.info.d
                else:
                    info.distortion_model, info.d = "plumb_bob", [0.0] * 5
                self.pub_info.publish(info)


def main():
    rclpy.init()
    node = WristDepthNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()