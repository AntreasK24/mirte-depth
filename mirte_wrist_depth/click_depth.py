import collections
import math

import cv2 as cv
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from cv_bridge import CvBridge

WIN = "wrist depth  (click = distance, q = quit)"


def key(stamp):
    return (stamp.sec, stamp.nanosec)


class ClickDepth(Node):
    def __init__(self):
        super().__init__("click_depth")
        image_topic = self.declare_parameter("image_topic", "/gripper_camera/image_raw/compressed").value
        self.patch = self.declare_parameter("patch", 5).value
        self.bridge = CvBridge()
        self.rgb = collections.OrderedDict()   # stamp -> bgr, recent frames only
        self.frame = None                      # (bgr, depth) that belong together
        self.info = None
        self.click = None                      # (u, v) in image pixels

        self.create_subscription(CompressedImage, image_topic, self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/wrist_depth/depth", self.on_depth, 1)
        self.create_subscription(CameraInfo, "/wrist_depth/camera_info", self.on_info, 1)

    def on_rgb(self, msg):
        bgr = cv.imdecode(np.frombuffer(msg.data, np.uint8), cv.IMREAD_COLOR)
        if bgr is None:
            return
        self.rgb[key(msg.header.stamp)] = bgr
        while len(self.rgb) > 60:
            self.rgb.popitem(last=False)

    def on_info(self, msg):
        self.info = msg

    def on_depth(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, "32FC1")
        bgr = self.rgb.get(key(msg.header.stamp))
        if bgr is None:                        # missed that frame: fall back to the newest
            if not self.rgb:
                return
            bgr = next(reversed(self.rgb.values()))
        if bgr.shape[:2] != depth.shape:
            bgr = cv.resize(bgr, (depth.shape[1], depth.shape[0]))
        self.frame = (bgr, depth)

    def measure(self, u, v):
        """(Z, range) in metres at pixel (u, v), median over a patch; None if no valid depth."""
        depth = self.frame[1]
        r = self.patch // 2
        win = depth[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
        if not np.isfinite(win).any():
            return None
        z = float(np.nanmedian(win))
        rng = None
        if self.info is not None and self.info.k[0] > 0:
            fx, cx, fy, cy = self.info.k[0], self.info.k[2], self.info.k[4], self.info.k[5]
            rng = z * math.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
        return z, rng

    def on_mouse(self, event, x, y, flags, param):
        if event != cv.EVENT_LBUTTONDOWN or self.frame is None:
            return
        w = self.frame[1].shape[1]
        self.click = (x % w, y)                # a click in either view means the same pixel
        m = self.measure(*self.click)
        if m is None:
            self.get_logger().info(f"pixel {self.click}: no valid depth")
        else:
            z, rng = m
            extra = f", range {rng * 100:.1f} cm" if rng is not None else ""
            self.get_logger().info(f"pixel {self.click}: Z {z * 100:.1f} cm{extra}")

    def draw(self):
        if self.frame is None:
            return
        bgr, depth = self.frame
        # log scale 5 cm .. 2 m, near = warm
        d = np.nan_to_num(depth, nan=0.0)
        valid = d > 0
        t = np.zeros_like(d)
        t[valid] = (np.log(d[valid]) - math.log(0.05)) / (math.log(2.0) - math.log(0.05))
        t = (1.0 - np.clip(t, 0, 1)) * 255
        vis = cv.applyColorMap(t.astype(np.uint8), cv.COLORMAP_TURBO)
        vis[~valid] = 0

        left, right = bgr.copy(), vis
        if self.click is not None:
            u, v = self.click
            m = self.measure(u, v)
            text = "no depth" if m is None else f"{m[0] * 100:.1f} cm"
            if m is not None and m[1] is not None:
                text += f" (range {m[1] * 100:.1f})"
            for img in (left, right):
                cv.drawMarker(img, (u, v), (255, 255, 255), cv.MARKER_CROSS, 20, 2)
                cv.putText(img, text, (u + 10, v - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv.putText(img, text, (u + 10, v - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv.imshow(WIN, np.hstack([left, right]))


def main():
    rclpy.init()
    node = ClickDepth()
    cv.namedWindow(WIN)
    cv.setMouseCallback(WIN, node.on_mouse)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.draw()
            if cv.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cv.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
