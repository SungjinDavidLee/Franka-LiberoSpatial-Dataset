#!/usr/bin/env python3
"""
수집 데이터 -> LeRobot v3.0 (GR00T 학습용) 변환.

action = (다음 TCP - 현재 TCP) / scale, 클립. grip 은 +1(open)/-1(close).
사용한 scale 은 norm_stats.json 에 저장한다. 롤아웃 역변환에 필요하다.

사용:
  cd ~/lerobot
  uv run python to_lerobot_groot.py <src_dir> <repo_id> [--fps 10]
"""
import argparse, glob, json, os
from pathlib import Path
import numpy as np
from PIL import Image

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

IMG_SIZE = 256
GRIP_OPEN_TH = 0.020
CLIP = 1.0


def canon_axis_angle(aa, ref):
    aa = np.asarray(aa, dtype=np.float64)
    n = float(np.linalg.norm(aa))
    if n < 1e-9:
        return aa
    alt = aa * (n - 2.0 * np.pi) / n
    return aa if np.linalg.norm(aa - ref) <= np.linalg.norm(alt - ref) else alt


def load_episode(ep):
    meta = json.loads((ep / "meta.json").read_text())
    out = []
    for f in meta["frames"]:
        i = f["i"]
        p_rgb = ep / "rgb" / f"{i:05d}.png"
        p_wri = ep / "wrist" / f"{i:05d}.png"
        if not (p_rgb.exists() and p_wri.exists()):
            break
        out.append((p_rgb, p_wri, f))
    return meta, out


def build_arrays(frames, ref_aa):
    tcp, aa, grip = [], [], []
    for _, _, f in frames:
        s = f["state"]
        tcp.append(s[0:3])
        aa.append(canon_axis_angle(s[3:6], ref_aa))
        grip.append(f["grip_width"])
    return np.array(tcp), np.array(aa), np.array(grip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("repo_id")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--robot-type", default="franka_fr3")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--scale-trans", type=float, default=None)
    ap.add_argument("--scale-rot", type=float, default=None)
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    eps = sorted(p for p in src.glob("ep_*") if (p / "meta.json").exists())
    if not eps:
        print(f"에피소드 없음: {src}"); return
    print(f"{len(eps)} 에피소드")

    meta0, fr0 = load_episode(eps[0])
    ref_aa = np.array(fr0[0][2]["state"][3:6], dtype=np.float64)
    n = float(np.linalg.norm(ref_aa))
    if n > np.pi:
        ref_aa = ref_aa * (n - 2.0 * np.pi) / n
    print(f"기준 axis-angle: {np.round(ref_aa, 4)}")

    dt_all, dr_all, loaded = [], [], []
    for ep in eps:
        meta, frames = load_episode(ep)
        if len(frames) < 3:
            print(f"  {ep.name}: 프레임 부족, 건너뜀"); continue
        tcp, aa, grip = build_arrays(frames, ref_aa)
        dt_all.append(np.diff(tcp, axis=0))
        dr_all.append(np.diff(aa, axis=0))
        loaded.append((ep, meta, frames, tcp, aa, grip))
    if not loaded:
        print("사용할 에피소드가 없습니다."); return

    dt = np.concatenate(dt_all); dr = np.concatenate(dr_all)
    s_t = args.scale_trans or float(np.percentile(np.abs(dt), 95))
    s_r = args.scale_rot or float(max(np.percentile(np.abs(dr), 95), 1e-4))
    print(f"정규화 계수  trans={s_t:.5f}  rot={s_r:.5f}")
    print(f"  trans |d| mean={np.abs(dt).mean():.5f} max={np.abs(dt).max():.5f}")
    print(f"  rot   |d| mean={np.abs(dr).mean():.5f} max={np.abs(dr).max():.5f}")

    feats = {
        "observation.images.image": {
            "dtype": "video", "shape": (IMG_SIZE, IMG_SIZE, 3),
            "names": ["height", "width", "rgb"]},
        "observation.images.wrist_image": {
            "dtype": "video", "shape": (IMG_SIZE, IMG_SIZE, 3),
            "names": ["height", "width", "rgb"]},
        "observation.state": {
            "dtype": "float32", "shape": (8,),
            "names": ["x","y","z","axis_angle1","axis_angle2","axis_angle3",
                      "gripper","gripper2"]},
        "action": {
            "dtype": "float32", "shape": (7,),
            "names": ["x","y","z","axis_angle1","axis_angle2","axis_angle3",
                      "gripper"]},
    }
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps,
                               features=feats, robot_type=args.robot_type,
                               use_videos=True)

    total = 0
    for ep, meta, frames, tcp, aa, grip in loaded:
        task = meta.get("instruction", "")
        n_f = len(frames)
        for k in range(n_f):
            g = float(grip[k])
            state = np.concatenate([tcp[k], aa[k], [g, -g]]).astype(np.float32)
            if k < n_f - 1:
                d_t = (tcp[k+1] - tcp[k]) / s_t
                d_r = (aa[k+1] - aa[k]) / s_r
                g_next = float(grip[k+1])
            else:
                d_t = np.zeros(3); d_r = np.zeros(3); g_next = g
            g_act = 1.0 if g_next > GRIP_OPEN_TH else -1.0
            action = np.concatenate([np.clip(d_t, -CLIP, CLIP),
                                     np.clip(d_r, -CLIP, CLIP),
                                     [g_act]]).astype(np.float32)
            p_rgb, p_wri, _ = frames[k]
            img = np.asarray(Image.open(p_rgb).convert("RGB")
                             .resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
            wri = np.asarray(Image.open(p_wri).convert("RGB")
                             .resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
            ds.add_frame({
                "observation.images.image": img,
                "observation.images.wrist_image": wri,
                "observation.state": state,
                "action": action,
                "task": task,
            })
        ds.save_episode()
        total += n_f
        print(f"  {ep.name}: {n_f} frames")

    print(f"\n완료. {len(loaded)} 에피소드 / {total} 프레임")
    stats = {
        "scale_trans": s_t, "scale_rot": s_r,
        "grip_open_th": GRIP_OPEN_TH, "clip": CLIP,
        "ref_axis_angle": ref_aa.tolist(),
        "fps": args.fps, "image_size": IMG_SIZE,
        "n_episodes": len(loaded), "n_frames": total,
        "note": "action = (next_tcp - tcp)/scale_trans, clip. grip +1 open / -1 close",
    }
    out = Path(str(ds.root)) / "norm_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    print(f"norm_stats: {out}")
    print(f"dataset   : {ds.root}")
    if args.push:
        ds.push_to_hub(); print(f"업로드: {args.repo_id}")


if __name__ == "__main__":
    main()
