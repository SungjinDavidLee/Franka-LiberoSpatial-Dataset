[English](README.md) | [한국어](README.ko.md)

# GR00T N1.7 × GELLO — Real-Robot Pick-and-Place on Franka FR3

Executing LIBERO-Spatial Task6 on a physical Franka Research 3.
Demonstrations are collected through GELLO teleoperation and used to
fine-tune GR00T N1.7 for the full pick-and-place sequence.

```
Task6: pick up the black bowl next to the cookie box and place it on the plate
```

Two black bowls are present in the scene. The core challenge is **spatial
relational grounding** — selecting the bowl *next to the cookie box*. The plate
is the destination, not the selection criterion.

![Scene layout](docs/samples/third_00000.png)

---

## Results

The model fine-tuned on 200 episodes **completed the full S1–S9 sequence**.
Before fine-tuning it could not even pass S1 (target selection).

| Stage | Sub-task | Baseline | 101 ep | **200 ep** |
|---|---|:---:|:---:|:---:|
| S1 | Target bowl selection from spatial instruction | ✗ | ✓ | ✓ |
| S2 | Approach target bowl | ✗ | ✓ | ✓ |
| S3 | Pre-grasp pose alignment | ✗ | △ | ✓ |
| S4 | Gripper insertion and contact | ✗ | △ | ✓ |
| S5 | Gripper closure and stable grasp | ✗ | △ | ✓ |
| S6 | Lift object | ✗ | ✓ | ✓ |
| S7 | Clear support surface and obstacles | ✗ | ✓ | ✓ |
| S8 | Stable transport to plate | ✗ | ✓ | ✓ |
| S9 | Alignment and descent over plate | ✗ | ✗ | **✓** |

### Effect of data scaling

Reproduction error measured on 60 frames of training data.

| | 101 ep | **200 ep** | Change |
|---|---|---|---|
| \|xyz\| mean | 62.3 mm | **49.5 mm** | -21 % |
| x | 44.5 | **35.3** | -21 % |
| y | 24.5 | **17.4** | -29 % |
| Gripper classification | 81.7 % | **95.0 %** | |

**The reversal in the grasp region was decisive.** With 101 episodes, error grew
as the gripper approached the bowl (67–76 mm). With 200 episodes it *shrinks*
near the object (43–48 mm) — precision improves exactly where it is needed.

Parameter tuning (checkpoint selection, denoising steps, gain, thresholds) did
not improve precision. **Only data scaling did.**

---

## Task execution

**Approach** — the target bowl beside the cookie box enters the wrist view

![Approach](docs/samples/wrist_00016.png)

**Grasp**

![Grasp](docs/samples/wrist_00024.png)

**Placement complete**

![Placement](docs/samples/wrist_00053.png)

---

## System

```
GELLO teleoperation   ─┐
gello_collect_groot.py ├─ Robot PC (TITAN RTX)
groot_rollout.py      ─┘
        │  sshfs shared-file IPC
        ▼
groot_action_writer.py ─┐
lerobot_train          ─┴─ Server (RTX PRO 6000 Blackwell)
```

| Component | Spec |
|---|---|
| Robot | Franka Research 3 + Franka Hand |
| Cameras | Intel RealSense D405 × 2 (overhead / wrist) |
| Leader arm | Custom GELLO (U-Arm Config3 + Feetech STS3215 × 8) |
| ROS 2 | Jazzy (`ROS_DOMAIN_ID=42`) |
| Policy | GR00T N1.7 (3B), LeRobot 0.6.2 |
| Base checkpoint | `nvidia/gr00t17-lerobot-libero_spatial-640` |

**Inference runs on the server.** The TITAN RTX lacks bf16 hardware support,
making the same model 27× slower (3536 ms vs 130 ms). Inference latency directly
affects alignment stability — reducing it from 3.5 s to 1.1 s cut grasp-position
jitter from 35 mm to 14 mm.

---

## Quick start

### Collection

```bash
./scripts/start_cameras.sh
./scripts/set_camera.sh
python3 scripts/check_bright.py        # compare against training-data brightness

# after bringing up the GELLO stack
python3 scripts/gello_collect_groot.py # 1 start / 2 save / 3 discard
```

### Convert and train

```bash
uv run python scripts/to_lerobot_groot.py <raw_path> local/task6_franka_v5 --fps 10

uv run python -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=local/task6_franka_v5 \
  --policy.type=groot \
  --policy.pretrained_path=nvidia/gr00t17-lerobot-libero_spatial-640 \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.embodiment_tag=new_embodiment \
  --policy.use_relative_actions=true \
  --policy.relative_exclude_joints='["gripper"]' \
  --policy.chunk_size=32 --policy.n_action_steps=32 \
  --policy.push_to_hub=false \
  --output_dir=outputs/task6_v7 --job_name=task6_v7 \
  --batch_size=16 --steps=12000 --save_freq=4000 --log_freq=50 --num_workers=4
```

### Rollout

```bash
# Server — policy
CKPT=outputs/task6_v7/checkpoints/012000/pretrained_model \
STATS_REPO=local/task6_franka_v5 DENOISE=4 \
uv run python scripts/groot_action_writer.py

# Robot PC — execution
./scripts/to_rollout.sh
DRY_RUN=0 YFLIP=0 \
  GAIN=0.03 MINCMD=0.25 MIN_ERR=0.012 \
  GAIN_HOLD=0.08 MINCMD_HOLD=0.45 \
  GRIP_TH=0.025 GRIP_Z_MAX=0.095 GRIP_LOOK=8 \
  GRIP_HOLD=1 GRIP_OPEN_MULT=30 GRIP_SETTLE=2.0 \
  KEXEC=3 MAXCMD=1.0 MAXNORM=1.2 MAXSTEPS=300 \
  STALL_N=60 STALL_MM=20 \
  Z_FLOOR=0.070 Z_SLOW=0.16 Z_SLOW_CMD=0.08 \
  python3 scripts/groot_rollout.py
```

---

## Critical details

All four items below must be correct. Getting any one wrong prevents grasping.
Full reasoning is in [`docs/TECHNICAL_GUIDE.md`](docs/TECHNICAL_GUIDE.md).

**Store actions as absolute TCP poses.** GR00T performs relativization
internally (`relative = action - state`). Pre-computing deltas causes double
processing and destroys inter-chunk consistency (boundary cosine -0.98).

```bash
--policy.use_relative_actions=true
--policy.relative_exclude_joints='["gripper"]'
```

**Use actual gripper width in metres, not ±1.** Without matching the unit used
in `state`, the scale differs by 100× and the model never learns CLOSE.

**Match inference preprocessing to training.** Omitting `dataset_meta` or
`return_uint8=True` inflates reproduction error 5× (0.032 → 0.17 m).

**The physical gripper closes 1.4 s after the command.** During that window the
policy begins the next motion, lifting before the grasp completes. The robot
must be held still after CLOSE (`GRIP_SETTLE`).

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/TECHNICAL_GUIDE.md`](docs/TECHNICAL_GUIDE.md) | Action representation, harness design, debugging decision tree, ruled-out hypotheses |
| [`docs/DATASET.md`](docs/DATASET.md) | Dataset specification, statistics, sample frames |

## Files

```
scripts/
├── gello_collect_groot.py    GELLO collection (observations only)
├── to_lerobot_groot.py       LeRobot v3.0 conversion
├── groot_action_writer.py    Policy server (runs on the server)
├── groot_rollout.py          ROS2 rollout adapter
├── check_action_format.py    Training-data reproduction check
├── diag_offline.py           Offline precision diagnostic (server)
├── check_bright.py           Camera brightness comparison
├── start_cameras.sh          Camera bringup (domain 42)
├── set_camera.sh             Exposure lock
└── to_rollout.sh             Switch to velocity controller
```

---

## Open work

**Success-rate measurement.** Full-sequence completion is confirmed, but no
N-trial success rate has been measured yet.

**Jitter during approach.** Commands spike at the `Z_SLOW` boundary.

**Temporal ensemble.** Averaging same-timestep predictions across chunks would
reduce variance. Adapter-side change only, no retraining required.

**Position control.** May relate to x error being twice y error (35 vs 17 mm).
