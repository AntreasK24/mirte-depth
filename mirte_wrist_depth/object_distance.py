"""Distance to an object seen by the wrist camera: OWL-ViT box + /wrist_depth/depth at its centre.

  ros2 launch mirte_wrist_depth wrist_depth.launch.py            # any backend
  ros2 run mirte_wrist_depth object_distance --ros-args -p classes:="['red mug']"
  ros2 param set /object_distance classes "['tennis ball']"      # change prompts while running

Intrinsics come from /wrist_depth/camera_info (the depth node's config/params.yaml).
Detection runs on the RGB frame the depth map was computed from (matched by stamp), so box and
depth line up even though depth lags. Depth = median over a patch (patch_frac of the box) at the
box centre. The window shows every box with its distance; the best one is green and also goes
to ~/point (PointStamped, metres, camera frame) and ~/distance (Float32, cm). q / Esc quits.
"""
import collections
import math
import threading
import time

import cv2 as cv
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Float32

from mirte_wrist_depth.detector import Detector

WIN = "object distance  (q = quit)"


def key(stamp):
    return (stamp.sec, stamp.nanosec)


def label(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


class ObjectDistance(Node):
    def __init__(self):
        super().__init__("object_distance")
        P = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        image_topic = P("image_topic", "/gripper_camera/image_raw/compressed")
        depth_topic = P("depth_topic", "/wrist_depth/depth")
        self.info_topic = info_topic = P("camera_info_topic", "/wrist_depth/camera_info")
        classes = list(P("classes", ["cup"]))
        model = P("model", "google/owlvit-base-patch32")     # or google/owlv2-base-patch16-ensemble (t-funs3d)
        threshold = P("threshold", 0.15)
        self.patch_frac = P("patch_frac", 0.2)
        self.info = None                          # depth node's camera_info: intrinsics

        self.get_logger().info(f"loading {model} ...")
        self.detector = Detector(model, classes, threshold)
        self.get_logger().info(f"{model} on {self.detector.device}, classes {classes}")
        self.add_on_set_parameters_callback(self.on_params)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.rgb = collections.OrderedDict()     # stamp -> bgr, recent frames
        self.pending = None                      # (header, bgr, depth) not processed yet

        self.create_subscription(CompressedImage, image_topic, self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self.on_depth, 1)
        self.create_subscription(CameraInfo, info_topic, self.on_info, 1)
        self.pub_point = self.create_publisher(PointStamped, "~/point", 1)
        self.pub_dist = self.create_publisher(Float32, "~/distance", 1)

    # --- ROS callbacks (executor thread) ---
    def on_params(self, params):
        for p in params:
            if p.name == "classes":
                self.detector.set_classes(list(p.value))
                self.get_logger().info(f"classes {list(p.value)}")
            elif p.name == "threshold":
                self.detector.threshold = float(p.value)
            elif p.name == "patch_frac":
                self.patch_frac = float(p.value)
        return SetParametersResult(successful=True)

    def on_rgb(self, msg):
        bgr = cv.imdecode(np.frombuffer(msg.data, np.uint8), cv.IMREAD_COLOR)
        if bgr is None:
            return
        with self.lock:
            self.rgb[key(msg.header.stamp)] = bgr
            while len(self.rgb) > 60:
                self.rgb.popitem(last=False)

    def on_info(self, msg):
        self.info = msg

    def on_depth(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, "32FC1")
        with self.lock:
            bgr = self.rgb.get(key(msg.header.stamp))
            if bgr is None:                      # missed that frame: newest one instead
                if not self.rgb:
                    return
                bgr = next(reversed(self.rgb.values()))
            self.pending = (msg.header, bgr, depth)

    # --- geometry ---
    def measure(self, depth, box):
        """Box -> (u, v, patch, Z, (X, Y, Z), range) or None. Metres, camera optical axes.
        Without camera_info yet, X = Y = 0 and range = Z."""
        h, w = depth.shape
        x1, y1, x2, y2 = box
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        rx = max(int(self.patch_frac * (x2 - x1) / 2), 2)
        ry = max(int(self.patch_frac * (y2 - y1) / 2), 2)
        ui, vi = int(round(u)), int(round(v))
        patch = (max(ui - rx, 0), max(vi - ry, 0), min(ui + rx + 1, w), min(vi + ry + 1, h))
        win = depth[patch[1]:patch[3], patch[0]:patch[2]]
        if not np.isfinite(win).any():
            return None
        z = float(np.nanmedian(win))
        info = self.info
        if info is None or info.k[0] <= 0:
            self.get_logger().warn(f"no camera_info on {self.info_topic}: range = Z",
                                   throttle_duration_sec=5.0)
            x = y = 0.0
        else:
            sx, sy = w / info.width, h / info.height  # intrinsics at this image size
            fx, cx, fy, cy = info.k[0] * sx, info.k[2] * sx, info.k[4] * sy, info.k[5] * sy
            x, y = (u - cx) / fx * z, (v - cy) / fy * z
        return dict(uv=(ui, vi), patch=patch, z=z, xyz=(x, y, z), range=math.sqrt(x * x + y * y + z * z))

    # --- main loop (GUI thread) ---
    def step(self):
        with self.lock:
            item, self.pending = self.pending, None
        if item is None:
            return None
        header, bgr, depth = item
        if bgr.shape[:2] != depth.shape:
            bgr = cv.resize(bgr, (depth.shape[1], depth.shape[0]))

        t0 = time.time()
        dets = self.detector(bgr)
        dt = time.time() - t0
        for d in dets:
            d["m"] = self.measure(depth, d["box"])
        dets.sort(key=lambda d: d["score"], reverse=True)
        best = next((d for d in dets if d["m"] is not None), None)

        if best is not None:
            m = best["m"]
            pt = PointStamped()
            pt.header = header
            pt.point.x, pt.point.y, pt.point.z = m["xyz"]
            self.pub_point.publish(pt)
            self.pub_dist.publish(Float32(data=m["range"] * 100.0))
            self.get_logger().info(f"{best['label']} ({best['score']:.2f}): {m['range'] * 100:.1f} cm "
                                   f"(Z {m['z'] * 100:.1f} cm)", throttle_duration_sec=1.0)

        vis = bgr.copy()
        for d in reversed(dets):                 # best drawn last, on top
            x1, y1, x2, y2 = (int(round(c)) for c in d["box"])
            color = (0, 220, 0) if d is best else (160, 160, 160)
            cv.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            m = d["m"]
            if m is None:
                text = f"{d['label']} {d['score']:.2f}: no depth"
            else:
                px1, py1, px2, py2 = m["patch"]
                cv.rectangle(vis, (px1, py1), (px2, py2), color, 1)
                cv.drawMarker(vis, m["uv"], color, cv.MARKER_CROSS, 14, 2)
                text = f"{d['label']} {d['score']:.2f}: {m['range'] * 100:.1f} cm"
            label(vis, text, (x1 + 3, max(y1 - 8, 18)), color=color)

        banner = (f"{best['label']}: {best['m']['range'] * 100:.1f} cm" if best is not None
                  else f"looking for {', '.join(self.detector.classes)}")
        label(vis, banner, (10, 30), scale=0.9, color=(0, 220, 0) if best is not None else (255, 255, 255))
        label(vis, f"OWL {dt * 1000:.0f} ms", (10, vis.shape[0] - 10), scale=0.5)
        return vis


def main():
    rclpy.init()
    node = ObjectDistance()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    cv.namedWindow(WIN)
    try:
        while rclpy.ok():
            vis = node.step()
            if vis is not None:
                cv.imshow(WIN, vis)
            if cv.waitKey(5) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
