#!/usr/bin/env python3
"""로봇 없이 정책 정밀도를 진단한다. 서버에서 실행."""
import time
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.factory import IMAGENET_STATS
from lerobot.policies.groot import GrootPolicy, GrootConfig
from lerobot.policies.groot.processor_groot import (
    make_groot_pre_post_processors_from_pretrained,
)

REPO = "local/task6_franka_v5"
BASE = "nvidia/GR00T-N1.7-3B"
CKPTS = {
    "4000": "outputs/task6_v7/checkpoints/004000/pretrained_model",
    "12000": "outputs/task6_v7/checkpoints/012000/pretrained_model",
}
N_SAMPLE = 60
DENOISE_LIST = [4, 16, 32]


def load_dataset():
    ds = LeRobotDataset(REPO, return_uint8=True)
    for key in ds.meta.camera_keys:
        ds.meta.stats.setdefault(key, {})
        for st, v in IMAGENET_STATS.items():
            ds.meta.stats[key][st] = torch.tensor(v, dtype=torch.float32)
    return ds


def make_policy(ckpt, denoise=None):
    cfg = GrootConfig.from_pretrained(ckpt)
    cfg.base_model_path = BASE
    if denoise is not None:
        cfg.num_inference_timesteps = denoise
    policy = GrootPolicy.from_pretrained(ckpt, config=cfg)
    policy.eval().to("cuda")
    return cfg, policy


def to_obs(s):
    return {
        "observation.images.image": s["observation.images.image"][None],
        "observation.images.wrist_image": s["observation.images.wrist_image"][None],
        "observation.state": s["observation.state"][None],
        "task": [s["task"]],
    }


def evaluate(ds, policy, pre, post, idxs):
    rows = []
    for i in idxs:
        s = ds[int(i)]
        gt = s["action"].numpy()
        with torch.no_grad():
            a = post(policy.predict_action_chunk(pre(to_obs(s)))).cpu().numpy()[0][0]
        rows.append({
            "err": np.abs(a[:3] - gt[:3]),
            "norm": float(np.linalg.norm(a[:3] - gt[:3])),
            "grip_gt": float(gt[6]),
            "grip_pred": float(a[6]),
            "z": float(s["observation.state"][2]),
        })
    return rows


def summarize(tag, rows):
    e = np.array([r["err"] for r in rows])
    n = np.array([r["norm"] for r in rows])
    print(f"\n[{tag}]  n={len(rows)}")
    print(f"  |xyz| mean {n.mean()*1000:6.1f} mm  median {np.median(n)*1000:6.1f}"
          f"  p90 {np.percentile(n,90)*1000:6.1f}")
    print(f"  axis mean   x {e[:,0].mean()*1000:5.1f}   y {e[:,1].mean()*1000:5.1f}"
          f"   z {e[:,2].mean()*1000:5.1f} mm")
    z = np.array([r["z"] for r in rows])
    low, high = z < 0.13, z >= 0.13
    if low.any():
        print(f"  grasp z<0.13   n={int(low.sum()):3d}  |xyz| {n[low].mean()*1000:6.1f} mm"
              f"  y {e[low,1].mean()*1000:5.1f} mm")
    if high.any():
        print(f"  approach z>=.13 n={int(high.sum()):3d}  |xyz| {n[high].mean()*1000:6.1f} mm"
              f"  y {e[high,1].mean()*1000:5.1f} mm")
    gt_c = np.array([r["grip_gt"] < 0.02 for r in rows])
    pr_c = np.array([r["grip_pred"] < 0.02 for r in rows])
    print(f"  gripper acc {float((gt_c==pr_c).mean())*100:.1f}%"
          f"  (CLOSE {int(gt_c.sum())} -> hit {int((gt_c&pr_c).sum())})")
    return float(n.mean())


def main():
    print("dataset load...")
    ds = load_dataset()
    rng = np.random.default_rng(0)
    idxs = rng.choice(ds.num_frames, size=N_SAMPLE, replace=False)
    print(f"  {ds.num_episodes} eps / {ds.num_frames} frames, eval {N_SAMPLE}")

    results = {}
    print("\n" + "=" * 60)
    print("1. checkpoint")
    print("=" * 60)
    for tag, ckpt in CKPTS.items():
        try:
            cfg, policy = make_policy(ckpt)
        except Exception as e:
            print(f"\n[{tag}] load fail: {e}")
            continue
        pre, post = make_groot_pre_post_processors_from_pretrained(
            cfg, ckpt, dataset_meta=ds.meta)
        results[tag] = summarize(f"checkpoint {tag}",
                                 evaluate(ds, policy, pre, post, idxs))
        del policy
        torch.cuda.empty_cache()

    best_tag = min(results, key=results.get) if results else "12000"
    ckpt = CKPTS[best_tag]
    print("\n" + "=" * 60)
    print(f"2. denoise sweep  (checkpoint {best_tag})")
    print("=" * 60)
    for d in DENOISE_LIST:
        cfg, policy = make_policy(ckpt, denoise=d)
        pre, post = make_groot_pre_post_processors_from_pretrained(
            cfg, ckpt, dataset_meta=ds.meta)
        s = ds[int(idxs[0])]
        for _ in range(2):
            with torch.no_grad():
                post(policy.predict_action_chunk(pre(to_obs(s))))
        torch.cuda.synchronize()
        t0 = time.time()
        rows = evaluate(ds, policy, pre, post, idxs)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / len(idxs) * 1000
        summarize(f"denoise {d}  ({dt:.0f} ms/frame)", rows)
        del policy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
