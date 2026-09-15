#!/usr/bin/env python3
"""
Task6 시연 수집기 - GELLO 텔레오퍼레이션 / GR00T 형식.

로봇 제어는 GELLO 스택이 담당한다. 이 스크립트는 관측만 기록한다.
모든 토픽은 ROS_DOMAIN_ID=42. 실행 전 source ~/gello_env.sh

키:  1 시작   2 저장   3 폐기   q 종료
"""
import json, os, shutil, sys, termios, threading, time, tty
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image as ImageMsg, JointState
from PIL import Image as PILImage

TOPIC_THIRD = "/camera/third/color/image_raw"
TOPIC_WRIST = "/camera/wrist/color/image_raw"
TOPIC_POSE  = "/franka_robot_state_broadcaster/current_pose"
TOPIC_GRIP  = "/franka_gripper/joint_states"
TOPIC_GELLO = "/gello/joint_states"
OUT_ROOT = Path("/home/pil/openvla_franka/task6/collect/episodes_groot")
HZ = 10.0

INSTRUCTION = "pick up the black bowl next to the cookie box and place it on the plate"
TASK_ID = "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate"


def quat_to_axis_angle(q):
    x, y, z, w = q
    n = float(np.sqrt(x*x + y*y + z*z))
    if n < 1e-9:
        return [0.0, 0.0, 0.0]
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    ang = 2.0 * float(np.arctan2(n, w))
    return [ang*x/n, ang*y/n, ang*z/n]


class Collector(Node):
    def __init__(self):
        super().__init__("task6_groot_collector")
        self.img_third = None; self.img_wrist = None
        self.tcp = None; self.quat = None; self.grip = None; self.gello = None
        self.recording = False; self.frames = []; self.ep_dir = None
        self.t_start = 0.0
        qos_img = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_st = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=10)
        self.create_subscription(ImageMsg, TOPIC_THIRD,
            lambda m: setattr(self, "img_third", self._np(m)), qos_img)
        self.create_subscription(ImageMsg, TOPIC_WRIST,
            lambda m: setattr(self, "img_wrist", self._np(m)), qos_img)
        self.create_subscription(PoseStamped, TOPIC_POSE, self._pose, qos_st)
        self.create_subscription(JointState, TOPIC_GRIP, self._grip, 10)
        self.create_subscription(JointState, TOPIC_GELLO, self._gello, 10)
        OUT_ROOT.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _np(msg):
        a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            a = a[:, :, ::-1]
        return a.copy()

    def _pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.tcp = [p.x, p.y, p.z]
        self.quat = [o.x, o.y, o.z, o.w]

    def _grip(self, msg):
        if msg.position:
            self.grip = float(msg.position[0])

    def _gello(self, msg):
        if msg.position:
            self.gello = list(msg.position)

    def ready(self):
        return (self.img_third is not None and self.img_wrist is not None
                and self.tcp is not None and self.grip is not None)

    def missing(self):
        m = []
        if self.img_third is None: m.append("third")
        if self.img_wrist is None: m.append("wrist")
        if self.tcp is None: m.append("tcp")
        if self.grip is None: m.append("gripper")
        return m

    def start_episode(self):
        if self.recording:
            print("\n  이미 기록 중입니다."); return
        if not self.ready():
            print(f"\n  관측 부족: {', '.join(self.missing())}"); return
        used = []
        for d in OUT_ROOT.glob("ep_*"):
            try:
                used.append(int(d.name.split("_")[1]))
            except (IndexError, ValueError):
                pass
        n = max(used) + 1 if used else 0
        self.ep_dir = OUT_ROOT / f"ep_{n:03d}"
        (self.ep_dir / "rgb").mkdir(parents=True, exist_ok=True)
        (self.ep_dir / "wrist").mkdir(parents=True, exist_ok=True)
        self.frames = []; self.t_start = time.time(); self.recording = True
        print(f"\n  RECORDING -> {self.ep_dir.name}")

    def capture(self):
        if not self.recording or self.ep_dir is None or not self.ready():
            return
        d = self.ep_dir
        if d is None:
            return
        i = len(self.frames)
        try:
            PILImage.fromarray(self.img_third).save(d / "rgb" / f"{i:05d}.png")
            PILImage.fromarray(self.img_wrist).save(d / "wrist" / f"{i:05d}.png")
        except Exception as e:
            print("\n  image save failed:", e); return
        if not self.recording or self.ep_dir is not d:
            return
        g = self.grip
        state = self.tcp + quat_to_axis_angle(self.quat) + [g, -g]
        self.frames.append({
            "i": i, "t": time.time(), "state": state,
            "tcp": list(self.tcp), "quat": list(self.quat),
            "grip_width": g,
            "gello": list(self.gello) if self.gello else None,
        })

    def end_episode(self, keep=True):
        self.recording = False
        if self.ep_dir is None:
            return
        if not keep:
            shutil.rmtree(self.ep_dir, ignore_errors=True)
            print("\n  DISCARDED"); self.ep_dir = None; return
        if not self.frames:
            shutil.rmtree(self.ep_dir, ignore_errors=True)
            print("\n  프레임 0개. 폐기합니다."); self.ep_dir = None; return
        h, w = self.img_third.shape[:2]
        gw = [f["grip_width"] for f in self.frames]
        meta = {
            "task": TASK_ID, "instruction": INSTRUCTION, "hz": HZ,
            "source": "gello_teleop",
            "state_format": ["x","y","z","axis_angle1","axis_angle2",
                             "axis_angle3","gripper","-gripper"],
            "action_note": "action 은 변환 단계에서 TCP 델타로 계산한다",
            "cameras": {"third": TOPIC_THIRD, "wrist": TOPIC_WRIST},
            "image_size": [h, w], "n_frames": len(self.frames),
            "duration_s": time.time() - self.t_start,
            "grip_min": min(gw), "grip_max": max(gw),
            "frames": self.frames,
        }
        (self.ep_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"\n  SAVED {self.ep_dir.name}  ({len(self.frames)} frames, "
              f"{meta['duration_s']:.1f}s, grip {min(gw):.4f}~{max(gw):.4f})")
        self.ep_dir = None

    def status(self):
        if self.tcp is None:
            print("\r  [관측 대기] " + ", ".join(self.missing()) + "      ",
                  end="", flush=True); return
        t = [round(v, 3) for v in self.tcp]
        g = "----" if self.grip is None else f"{self.grip:.4f}"
        rec = "REC" if self.recording else "---"
        print(f"\r  {rec} f={len(self.frames):4d} tcp={t} grip={g}   ",
              end="", flush=True)


def getch():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "42":
        print("경고: ROS_DOMAIN_ID 가 42 가 아닙니다. source ~/gello_env.sh 먼저 실행.")
        print(f"  현재: {os.environ.get('ROS_DOMAIN_ID')}")
    rclpy.init()
    node = Collector()
    stop_ev = threading.Event()
    threading.Thread(target=lambda: [rclpy.spin_once(node, timeout_sec=0.02)
                     for _ in iter(lambda: not stop_ev.is_set(), False)],
                     daemon=True).start()

    def loop():
        dt = 1.0 / HZ
        while not stop_ev.is_set():
            node.capture(); node.status(); time.sleep(dt)
    threading.Thread(target=loop, daemon=True).start()

    print(__doc__)
    print(f"  OUT = {OUT_ROOT}")
    print(f"  HZ  = {HZ}\n")
    try:
        while True:
            c = getch()
            if c == "1": node.start_episode()
            elif c == "2" and node.recording: node.end_episode(True)
            elif c == "3" and node.recording: node.end_episode(False)
            elif c == "q": break
    except KeyboardInterrupt:
        pass
    finally:
        if node.recording:
            node.end_episode(True)
        stop_ev.set(); time.sleep(0.2)
        node.destroy_node(); rclpy.shutdown()
        print("\nstopped.")


if __name__ == "__main__":
    main()
