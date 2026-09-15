#!/usr/bin/env python3
"""학습 데이터를 정책에 넣어 예측 액션과 정답 액션을 비교한다."""
import os
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.groot import GrootPolicy, GrootConfig
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors_from_pretrained

CKPT = os.environ.get("CKPT", "/home/pil/groot_ckpt/task6_v2_8000")
BASE = "nvidia/GR00T-N1.7-3B"
REPO = "local/task6_franka_v2"
N = int(os.environ.get("N", "6"))

print("데이터셋 로드...")
ds = LeRobotDataset(REPO)
print(f"  {ds.num_episodes} eps / {ds.num_frames} frames")

print("정책 로드...")
cfg = GrootConfig.from_pretrained(CKPT)
cfg.base_model_path = BASE
policy = GrootPolicy.from_pretrained(CKPT, config=cfg)
policy.eval().to("cuda")
pre, post = make_groot_pre_post_processors_from_pretrained(cfg, CKPT)
print("로드 완료\n")

np.set_printoptions(precision=3, suppress=True)
idxs = np.linspace(0, ds.num_frames - 20, N, dtype=int)

for i in idxs:
    s = ds[int(i)]
    obs = {
        "observation.images.image": s["observation.images.image"][None].to(torch.float32) * 255.0,
        "observation.images.wrist_image": s["observation.images.wrist_image"][None].to(torch.float32) * 255.0,
        "observation.state": s["observation.state"][None],
        "task": [s["task"]],
    }
    with torch.no_grad():
        chunk = post(policy.predict_action_chunk(pre(obs)))
    pred = chunk.detach().cpu().numpy()[0]

    gt = s["action"].numpy()
    ep = int(s["episode_index"])
    fr = int(s["frame_index"])
    err = np.abs(pred[0] - gt)

    print(f"idx {i:5d}  ep {ep:3d} frame {fr:3d}")
    print(f"  정답 {gt}")
    print(f"  예측 {pred[0]}")
    print(f"  오차 {err}   |xyz| {np.linalg.norm(err[:3]):.3f}")
    print()
