#!/usr/bin/env python3
"""GR00T 액션 writer. /tmp/groot_obs.npz 를 감시해 액션을 /tmp/groot_action.json 에 쓴다."""
import json, os, time
from pathlib import Path
import numpy as np
import torch
from lerobot.policies.groot import GrootPolicy, GrootConfig
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors_from_pretrained

CKPT = os.environ.get("CKPT", "nvidia/gr00t17-lerobot-libero_spatial-640")
BASE = "nvidia/GR00T-N1.7-3B"
OBS  = Path("/tmp/groot_obs.npz")
ACT  = Path("/tmp/groot_action.json")
TMP  = Path("/tmp/groot_action.json.tmp")
INSTR = os.environ.get("INSTR",
    "pick up the black bowl next to the cookie box and place it on the plate")

def to_tensor(a):
    return torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float()

def main():
    print(f"CKPT  = {CKPT}")
    print(f"INSTR = {INSTR}")
    print("정책 로드 중...")
    cfg = GrootConfig.from_pretrained(CKPT)
    cfg.base_model_path = BASE
    cfg.num_inference_timesteps = int(os.environ.get("DENOISE", "16"))
    print(f"denoising steps = {cfg.num_inference_timesteps}")
    policy = GrootPolicy.from_pretrained(CKPT, config=cfg)
    policy.eval().to("cuda")
    policy = policy.to(torch.bfloat16)
    policy = policy.to(torch.bfloat16)
    pre, post = make_groot_pre_post_processors_from_pretrained(cfg, CKPT)
    print("로드 완료. 관측 대기 중...")

    last_seq = (-1, 0.0)
    while True:
        try:
            if not OBS.exists():
                time.sleep(0.02); continue
            d = np.load(OBS)
            seq = int(d["seq"]) if "seq" in d else -1
            ts = float(d["t"]) if "t" in d else 0.0
            if (seq, ts) == last_seq:
                time.sleep(0.02); continue
            last_seq = (seq, ts)

            t0 = time.time()
            obs = {
                "observation.images.image": to_tensor(d["image"]),
                "observation.images.wrist_image": to_tensor(d["wrist_image"]),
                "observation.state": torch.from_numpy(d["state"])[None],
                "task": [INSTR],
            }
            with torch.no_grad():
                chunk = post(policy.predict_action_chunk(pre(obs)))
            a = chunk.detach().cpu().numpy()[0]
            dt = time.time() - t0

            TMP.write_text(json.dumps({
                "seq": seq, "t": time.time(), "infer_s": dt,
                "chunk": a.tolist(),
            }))
            os.replace(TMP, ACT)
            print(f"  seq={seq:4d}  {dt*1000:5.0f}ms  "
                  f"a0=[{a[0,0]:+.3f} {a[0,1]:+.3f} {a[0,2]:+.3f}] g={a[0,6]:+.2f}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print("  error:", e); time.sleep(0.2)

if __name__ == "__main__":
    main()
