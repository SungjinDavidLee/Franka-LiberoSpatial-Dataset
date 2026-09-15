#!/usr/bin/env python3
"""카메라 밝기를 학습 데이터와 비교한다."""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from PIL import Image as PILImage

TARGET = {"third": (163.0, [147.3, 171.4, 170.3]),
          "wrist": (133.4, [126.4, 136.0, 137.9])}

def main():
    rclpy.init()
    n = Node("bright_check")
    buf = {}
    q = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                   history=HistoryPolicy.KEEP_LAST, depth=1)
    def mk(k):
        def cb(m):
            a = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, 3)
            buf[k] = a[:, :, ::-1].copy() if m.encoding == "bgr8" else a.copy()
        return cb
    n.create_subscription(Image, "/camera/third/color/image_raw", mk("third"), q)
    n.create_subscription(Image, "/camera/wrist/color/image_raw", mk("wrist"), q)
    t0 = time.time()
    while time.time() - t0 < 5 and len(buf) < 2:
        rclpy.spin_once(n, timeout_sec=0.05)
    for k in ("third", "wrist"):
        if k not in buf:
            print(f"{k}: 수신 없음"); continue
        r = np.asarray(PILImage.fromarray(buf[k]).resize((256, 256), PILImage.BILINEAR))
        ch = [round(float(r[:, :, c].mean()), 1) for c in range(3)]
        tot = round(float(r.mean()), 1)
        tt, tch = TARGET[k]
        print(f"{k}  현재 {ch} 전체 {tot}")
        print(f"       목표 {tch} 전체 {tt}   차이 {tot - tt:+.1f}")
    n.destroy_node(); rclpy.shutdown()

if __name__ == "__main__":
    main()
