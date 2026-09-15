#!/usr/bin/env python3
"""
GR00T -> Franka 롤아웃 어댑터.

관측  /tmp/groot_obs.npz      <- 이 스크립트가 쓴다
액션  /tmp/groot_action.json  <- 정책(groot_action_writer.py)이 쓴다

컨트롤러는 회전 명령을 버리므로 회전은 보내지 않는다.
속도/가속도 제한은 컨트롤러가 자체적으로 건다.

환경변수:
  DRY_RUN=1 SCALE=0.7 MAXCMD=0.15 MAXNORM=0.20
  KEXEC=8 MAXSTEPS=120 YFLIP=1 TAG=baseline IMGEVERY=10
"""
import json, os, time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.action import ActionClient
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image as ImageMsg, JointState
from PIL import Image as PILImage
from franka_msgs.action import Move, Grasp

TOPIC_THIRD = "/camera/third/color/image_raw"
TOPIC_WRIST = "/camera/wrist/color/image_raw"
TOPIC_POSE  = "/franka_robot_state_broadcaster/current_pose"
TOPIC_GRIP  = "/franka_gripper/joint_states"

OBS     = Path("/tmp/groot_obs.npz")
OBS_TMP = Path("/tmp/groot_obs_tmp.npz")
ACT     = Path("/tmp/groot_action.json")
LOG_ROOT = Path("/home/pil/openvla_franka/task6/groot_rollouts")

DRY_RUN  = os.environ.get("DRY_RUN", "1") == "1"
# 파인튜닝 모델용 정규화 역변환
#   정책 액션 a -> 실제 변위 a * SCALE_TRANS [m]
#   10Hz 이므로 속도 = a * SCALE_TRANS * HZ [m/s]
#   컨트롤러는 cmd * 0.05 / 1.0 [m/s] 로 해석하므로
#   cmd = a * SCALE_TRANS * HZ / 0.05
SCALE_TRANS = float(os.environ.get("SCALE_TRANS", "0.04329"))
CTRL_POS_SCALE = 0.05
_auto = SCALE_TRANS * 5.0 / CTRL_POS_SCALE      # HZ=5 기준
SCALE    = float(os.environ.get("SCALE", str(round(_auto, 3))))
MAXCMD   = float(os.environ.get("MAXCMD", "0.15"))
MAXNORM  = float(os.environ.get("MAXNORM", "0.20"))
KEXEC    = int(os.environ.get("KEXEC", "8"))
MAXSTEPS = int(os.environ.get("MAXSTEPS", "120"))
YFLIP    = os.environ.get("YFLIP", "1") == "1"
TAG      = os.environ.get("TAG", "baseline")
IMGEVERY = int(os.environ.get("IMGEVERY", "10"))

INSTRUCTION = "pick up the black bowl next to the cookie box and place it on the plate"

HZ = 5.0
IMG_SIZE = 256
ACT_TIMEOUT = 30.0

WS_X = (0.30, 0.78)
WS_Y = (-0.35, 0.40)
WS_Z = (0.070, 0.50)

OPEN_WIDTH, CLOSE_WIDTH = 0.08, 0.01
GRIP_SPEED, GRIP_FORCE = 0.05, 30.0
GRIP_FALLBACK = 0.0388
GRIP_CLOSE_TH = 0.0


def quat_to_axis_angle(q):
    x, y, z, w = q
    n = float(np.sqrt(x*x + y*y + z*z))
    if n < 1e-9:
        return np.zeros(3, dtype=np.float32)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    ang = 2.0 * float(np.arctan2(n, w))
    return np.array([ang*x/n, ang*y/n, ang*z/n], dtype=np.float32)


def resize_rgb(a, size=IMG_SIZE):
    return np.asarray(PILImage.fromarray(a).resize((size, size),
                      PILImage.BILINEAR), dtype=np.uint8)


class Rollout(Node):
    def __init__(self):
        super().__init__("groot_rollout")
        self.img_third = None; self.img_wrist = None
        self.tcp = None; self.quat = None; self.grip = None
        self.gripper = "OPEN"; self.cmd = [0.0, 0.0, 0.0]
        qos_img = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_st = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                            history=HistoryPolicy.KEEP_LAST, depth=10)
        self.pub = self.create_publisher(Float64MultiArray, "/openvla/action", 10)
        self.create_subscription(ImageMsg, TOPIC_THIRD,
            lambda m: setattr(self, "img_third", self._np(m)), qos_img)
        self.create_subscription(ImageMsg, TOPIC_WRIST,
            lambda m: setattr(self, "img_wrist", self._np(m)), qos_img)
        self.create_subscription(PoseStamped, TOPIC_POSE, self._pose, qos_st)
        self.create_subscription(JointState, TOPIC_GRIP, self._grip_cb, 10)
        self.move_cli = ActionClient(self, Move, "/franka_gripper/move")
        self.grasp_cli = ActionClient(self, Grasp, "/franka_gripper/grasp")

    @staticmethod
    def _np(msg):
        a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            a = a[:, :, ::-1]
        return a.copy()

    def _pose(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.tcp = np.array([p.x, p.y, p.z], dtype=np.float32)
        self.quat = (o.x, o.y, o.z, o.w)

    def _grip_cb(self, msg):
        if msg.position:
            self.grip = float(msg.position[0])

    def ready(self):
        return (self.img_third is not None and self.img_wrist is not None
                and self.tcp is not None)

    def in_workspace(self):
        x, y, z = self.tcp
        return (WS_X[0] <= x <= WS_X[1] and WS_Y[0] <= y <= WS_Y[1]
                and WS_Z[0] <= z <= WS_Z[1])

    def clamp_toward_ws(self, cmd):
        out = list(cmd)
        for i, (lo, hi) in enumerate((WS_X, WS_Y, WS_Z)):
            if self.tcp[i] <= lo and out[i] < 0:
                out[i] = 0.0
            if self.tcp[i] >= hi and out[i] > 0:
                out[i] = 0.0
        return out

    def limit(self, v):
        out = [float(np.clip(x, -MAXCMD, MAXCMD)) for x in v]
        n = float(np.linalg.norm(out))
        if n > MAXNORM and n > 1e-9:
            out = [x * MAXNORM / n for x in out]
        return out

    def send(self):
        if DRY_RUN:
            return
        m = Float64MultiArray()
        g = 1.0 if self.gripper == "OPEN" else 0.0
        m.data = [self.cmd[0], self.cmd[1], self.cmd[2], 0.0, 0.0, 0.0, g]
        self.pub.publish(m)

    def stop(self):
        self.cmd = [0.0, 0.0, 0.0]
        self.send()

    def set_gripper(self, want):
        if want == self.gripper:
            return False
        self.gripper = want
        if DRY_RUN:
            return True
        if want == "OPEN":
            g = Move.Goal(); g.width = OPEN_WIDTH; g.speed = GRIP_SPEED
            if self.move_cli.wait_for_server(timeout_sec=2.0):
                self.move_cli.send_goal_async(g)
        else:
            g = Grasp.Goal(); g.width = CLOSE_WIDTH
            g.speed = GRIP_SPEED; g.force = GRIP_FORCE
            g.epsilon.inner = 0.05; g.epsilon.outer = 0.05
            if self.grasp_cli.wait_for_server(timeout_sec=2.0):
                self.grasp_cli.send_goal_async(g)
        return True

    def state8(self):
        g = self.grip if self.grip is not None else GRIP_FALLBACK
        return np.concatenate([self.tcp, quat_to_axis_angle(self.quat),
                               [g, -g]]).astype(np.float32)

    def write_obs(self, seq):
        np.savez(OBS_TMP, image=resize_rgb(self.img_third),
                 wrist_image=resize_rgb(self.img_wrist),
                 state=self.state8(),
                 seq=np.int64(seq), t=np.float64(time.time()))
        os.replace(OBS_TMP, OBS)

    def wait_action(self, seq, t_req):
        t0 = time.time()
        while time.time() - t0 < ACT_TIMEOUT:
            try:
                d = json.loads(ACT.read_text())
                if int(d["seq"]) == seq and float(d["t"]) > t_req:
                    return (np.array(d["chunk"], dtype=np.float64),
                            float(d.get("infer_s", 0.0)))
            except Exception:
                pass
            rclpy.spin_once(self, timeout_sec=0.02)
        return None, 0.0

    def save_images(self, d, i):
        PILImage.fromarray(resize_rgb(self.img_third)).save(d / f"{i:04d}_image.png")
        PILImage.fromarray(resize_rgb(self.img_wrist)).save(d / f"{i:04d}_wrist.png")


def next_trial_dir():
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    used = []
    for p in LOG_ROOT.glob(f"{TAG}_*"):
        try:
            used.append(int(p.name.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            pass
    n = max(used) + 1 if used else 0
    d = LOG_ROOT / f"{TAG}_{n:03d}"
    (d / "obs").mkdir(parents=True, exist_ok=True)
    return d, n


def main():
    rclpy.init()
    node = Rollout()
    trial_dir, trial_n = next_trial_dir()

    print("=" * 64)
    print(f"  TAG={TAG}  trial={trial_n:03d}")
    print(f"  DRY_RUN={DRY_RUN}  SCALE={SCALE}  MAXCMD={MAXCMD}  MAXNORM={MAXNORM}")
    print(f"  KEXEC={KEXEC}  MAXSTEPS={MAXSTEPS}  YFLIP={YFLIP}")
    print(f"  WS x{WS_X} y{WS_Y} z{WS_Z}")
    print(f"  LOG {trial_dir}")
    if DRY_RUN:
        print("  ** DRY RUN: 로봇에 아무것도 보내지 않습니다 **")
    print("=" * 64)

    print("관측 대기...")
    t0 = time.time()
    while time.time() - t0 < 15.0 and not node.ready():
        rclpy.spin_once(node, timeout_sec=0.05)
    if not node.ready():
        print("실패: 관측 없음")
        print(f"  third={node.img_third is not None} wrist={node.img_wrist is not None} tcp={node.tcp is not None}")
        node.destroy_node(); rclpy.shutdown(); return

    start_tcp = node.tcp.copy()
    if not node.in_workspace():
        print(f"경고: 시작 TCP {start_tcp} 가 작업공간 밖입니다. 중단.")
        node.destroy_node(); rclpy.shutdown(); return

    frames = []; dt = 1.0 / HZ
    step = 0; seq = 0; reason = "maxsteps"
    t_start = time.time()

    try:
        while step < MAXSTEPS:
            t_req = time.time()
            node.write_obs(seq)
            chunk, infer_s = node.wait_action(seq, t_req)
            seq += 1
            if chunk is None:
                reason = "no_action"
                print("\n  액션 없음 / 타임아웃. 정지.")
                break

            for k in range(min(KEXEC, len(chunk))):
                a = chunk[k]
                raw = [a[0]*SCALE, a[1]*SCALE, a[2]*SCALE]
                if YFLIP:
                    raw[1] = -raw[1]
                cmd = node.limit(raw)
                cmd = node.clamp_toward_ws(cmd)
                node.cmd = cmd

                want = "CLOSE" if a[6] < GRIP_CLOSE_TH else "OPEN"
                if node.set_gripper(want):
                    print(f"\n  step {step:3d} gripper -> {want}")

                node.send()
                if IMGEVERY and step % IMGEVERY == 0:
                    node.save_images(trial_dir / "obs", step)

                frames.append({
                    "step": step, "seq": seq-1, "chunk_k": k,
                    "t": time.time(), "infer_s": infer_s,
                    "tcp": node.tcp.tolist(), "quat": list(node.quat),
                    "grip_width": node.grip, "gripper": node.gripper,
                    "policy_action": a.tolist(), "cmd": cmd,
                })

                print(f"\r  step {step:3d} tcp=[{node.tcp[0]:.3f} {node.tcp[1]:.3f} "
                      f"{node.tcp[2]:.3f}] cmd=[{cmd[0]:+.3f} {cmd[1]:+.3f} "
                      f"{cmd[2]:+.3f}] {node.gripper}   ", end="", flush=True)

                t1 = time.time()
                while time.time() - t1 < dt:
                    rclpy.spin_once(node, timeout_sec=0.01)
                step += 1

                if not node.in_workspace():
                    reason = "workspace"
                    print(f"\n  작업공간 이탈 {node.tcp}. 정지.")
                    step = MAXSTEPS; break
                if step >= MAXSTEPS:
                    break
    except KeyboardInterrupt:
        reason = "interrupt"
        print("\n  사용자 중단")
    finally:
        try:
            node.stop(); time.sleep(0.2)
        except Exception:
            pass

    elapsed = time.time() - t_start
    end_tcp = node.tcp.copy() if node.tcp is not None else start_tcp
    moved = float(np.linalg.norm(end_tcp - start_tcp))

    print()
    print(f"  종료: {reason}   {step} steps   {elapsed:.1f}s")
    print(f"  시작 TCP {start_tcp}")
    print(f"  종료 TCP {end_tcp}")
    print(f"  총 이동 {moved*1000:.1f} mm")

    result = ""
    try:
        result = input("\n  결과 [s]성공 / [f]실패 / [x]무효 / 엔터=미기록: ").strip()
    except EOFError:
        pass
    result = {"s": "success", "f": "failure", "x": "void"}.get(result, "unrecorded")

    meta = {
        "tag": TAG, "trial": trial_n, "result": result, "reason": reason,
        "instruction": INSTRUCTION,
        "params": {"dry_run": DRY_RUN, "scale": SCALE, "maxcmd": MAXCMD,
                   "maxnorm": MAXNORM, "kexec": KEXEC, "maxsteps": MAXSTEPS,
                   "yflip": YFLIP, "hz": HZ, "ws_x": WS_X, "ws_y": WS_Y,
                   "ws_z": WS_Z, "grip_close_th": GRIP_CLOSE_TH},
        "n_steps": step, "elapsed_s": elapsed,
        "start_tcp": start_tcp.tolist(), "end_tcp": end_tcp.tolist(),
        "moved_m": moved, "frames": frames,
    }
    (trial_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  기록: {trial_dir}/meta.json   결과={result}")

    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
