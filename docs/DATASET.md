[English](DATASET.md) | [한국어](DATASET.ko.md)

# Dataset — Task6 FR3 GELLO Demonstrations

Physical Franka FR3 demonstrations collected via GELLO teleoperation,
used to fine-tune GR00T N1.7.

```
Task: pick up the black bowl next to the cookie box and place it on the plate
```

---

## 1. Scale

| Item | Value |
|---|---|
| Episodes | 200 |
| Frames | 11,381 |
| Sampling rate | 10 Hz |
| Episode length | mean 20.2 s (15.9 – 31.9) |
| Raw size | 11 GB (PNG) |
| LeRobot v3.0 | 80 MB (AV1 encoded, ~140× compression) |

Average 57 frames per episode. 173 of the 200 episodes contain both a detected
grasp and release (the remaining 27 were saved just before release or ended with
the gripper still closed).

---

## 2. Collection environment

| Component | Spec |
|---|---|
| Robot | Franka Research 3 + Franka Hand |
| Control | `joint_impedance_controller` (GELLO teleoperation) |
| Cameras | Intel RealSense D405 × 2, 848×480 @ 30 fps |
| · third | Tripod-mounted, overhead |
| · wrist | Gripper-side mount |
| Leader arm | Custom GELLO (U-Arm Config3 + Feetech STS3215 × 8) |

### Camera exposure

Auto-exposure and auto white balance were disabled and fixed. Exposure values
themselves varied per session with lighting conditions, but **the resulting
brightness was matched to the values below.**

| | Overall mean | Channels [R, G, B] |
|---|---|---|
| third | 163.0 | [147.3, 171.4, 170.3] |
| wrist | 133.4 | [126.4, 136.0, 137.9] |

Measured as whole-episode averages after resizing to 256×256. Individual frames
(e.g. the grasp moment) are much darker because the bowl fills the view, so a
single frame must not be used as reference.

---

## 3. Raw format

```
episodes_groot/ep_XXX/
├── rgb/00000.png      third view, 848×480
├── wrist/00000.png    wrist view, 848×480
└── meta.json
```

`meta.json` structure:

```json
{
  "task": "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
  "instruction": "pick up the black bowl next to the cookie box and place it on the plate",
  "hz": 10.0,
  "source": "gello_teleop",
  "state_format": ["x","y","z","axis_angle1","axis_angle2","axis_angle3",
                   "gripper","-gripper"],
  "cameras": {"third": "...", "wrist": "..."},
  "image_size": [480, 848],
  "n_frames": 54,
  "duration_s": 19.1,
  "grip_min": 0.0031, "grip_max": 0.0401,
  "frames": [
    {
      "i": 0,
      "t": 1789103463.85,
      "state": [x, y, z, aa1, aa2, aa3, g, -g],
      "tcp": [x, y, z],
      "quat": [qx, qy, qz, qw],
      "grip_width": 0.0401,
      "gello": [j1, ..., j7]
    }
  ]
}
```

**Actions are not stored in the raw data.** Only absolute TCP values are kept;
actions are constructed during conversion. Changing the action representation
requires no re-collection.

The `gello` field holds leader-arm joint angles and is not used for training.
It is kept to leave room for future joint-space experiments.

---

## 4. LeRobot v3.0 format

Feature layout matches `nvidia/gr00t17-lerobot-libero_spatial-640`.

| Feature | dtype | shape |
|---|---|---|
| `observation.images.image` | video | (256, 256, 3) |
| `observation.images.wrist_image` | video | (256, 256, 3) |
| `observation.state` | float32 | (8,) |
| `action` | float32 | (7,) |

```python
state[t]  = [x, y, z, aa1, aa2, aa3, grip_width, -grip_width]   # current
action[t] = [x, y, z, aa1, aa2, aa3, grip_width]_{t+1}          # next, absolute
```

**Actions are absolute TCP poses.** GR00T relativizes internally
(`relative = action - state`), so pre-computing deltas causes double processing.

The gripper uses **actual finger width in metres**, not ±1, matching the unit
used in `state` to avoid scale imbalance against the other dimensions.

Axis-angle ±π discontinuity is canonicalized against `ref_axis_angle`.

### Normalization stats (`norm_stats.json`)

```json
{
  "scale_trans": 0.039374962449073764,
  "scale_rot": 0.0765326834295261,
  "grip_open_th": 0.02,
  "ref_axis_angle": [3.104843560143803, -0.09344623319771465, 0.006496844506607578],
  "fps": 10,
  "image_size": 256,
  "n_episodes": 200,
  "n_frames": 11381
}
```

`scale_trans` and `scale_rot` are remnants of the earlier delta representation
and are not used for action construction in the current absolute format. They
are retained for reference.

`ref_axis_angle` is required by the rollout adapter to align the physical
state's rotation sign with the training data.

---

## 5. Statistics

### Grasp-moment TCP (n = 200)

| Axis | mean | min | max | std |
|---|---|---|---|---|
| x | 0.6774 | 0.5463 | 0.7820 | 0.0574 |
| y | 0.0649 | -0.1112 | 0.2561 | 0.0696 |
| z | **0.0875** | **0.0618** | **0.1043** | **0.0073** |

**z variance is small** (std 7.3 mm). Grasp height is determined by bowl
geometry and is therefore nearly constant. The rollout's `Z_FLOOR` value is
derived from this distribution.

x and y are broadly spread, reflecting varied object placement.

### Release-moment TCP (n = 173)

| Axis | mean | min | max | std |
|---|---|---|---|---|
| x | 0.6581 | 0.4820 | 0.8112 | 0.0970 |
| y | 0.0607 | -0.1212 | 0.2874 | 0.1014 |
| z | 0.1052 | 0.0688 | 0.1644 | 0.0116 |

### Grasp → release change (population mean)

```
x   -19.3 mm
y    -4.2 mm
z   +17.7 mm
```

> Per-episode change is far larger. `ep_050`, for example, showed -176 mm in x.
> Because the plate was moved every trial, release-x standard deviation reaches
> 97 mm. **A single episode's value must not be generalized as a dataset
> property.**

### Gripper

| Item | Value |
|---|---|
| Open width | 0.0401 m |
| Post-grasp width | mean 0.0036, min 0.0027, max 0.0084 |
| CLOSE frame ratio | 49.7 % |

Post-grasp width of 0.0036 m means the gripper closes almost completely — the
black bowl's wall is thin enough that the fingers nearly meet. During rollout,
a `grip_width` above 0.01 indicates a failed grasp.

### Frame distribution

| Item | Value |
|---|---|
| z < 0.13 frames | 65.2 % |
| Per-step TCP travel | mean 9–12 mm, p95 40–45 mm |
| Pre-grasp dwell | 12–18 steps (1.2–1.8 s) stationary |

**A pre-grasp dwell exists.** The operator reached the grasp position, verified
it, then closed the gripper. The policy learns this pattern, so a rollout not
closing immediately upon reaching the grasp position is normal behaviour.

---

## 6. Collection procedure

```
1 (start recording) → approach → descend → align (12–18 step dwell) → grasp
→ transport → release → 2 (save)
→ (outside recording) return leader arm → rearrange objects
```

Always return after saving. Including the return inside the recording would
teach the policy to "release and go back to start".

### Placement variety

Two black bowls (target / distractor) were alternated on either side of the
cookie box, and the plate was moved every trial. The resulting grasp-position
standard deviations are 57 mm in x and 70 mm in y.

### Discard criteria

Episodes where the bowl was dropped, landed outside the plate, or was caught at
the edge while being pushed were discarded with the `3` key. Imprecise examples
mixed into the dataset prevent precision from improving.

---

## 7. Training results

| Data | Steps | Reproduction error \|xyz\| | x | y | z | Gripper accuracy |
|---|---|---|---|---|---|---|
| 101 ep | 6000 | 62.3 mm | 44.5 | 24.5 | 17.4 | 81.7 % |
| **200 ep** | **12000** | **49.5 mm** | **35.3** | **17.4** | **16.7** | **95.0 %** |

Reproduction error over 60 frames of training data. Doubling the data reduced
**position error by 21 % and y error by 29 %**, and raised gripper
classification from 81.7 % to 95.0 %.

**The reversal in the grasp region matters most.**

| | 101 ep | 200 ep |
|---|---|---|
| Grasp region (z < 0.13) | 67–76 mm | **42.8–48.4 mm** |
| Approach region (z ≥ 0.13) | 49–63 mm | 58.3–64.9 mm |

With 101 episodes, error grew closer to the bowl; with 200 it shrinks.
Precision improved where it is needed, which is what produced the physical
grasp success.

---

## 8. Reproduction

### Conversion

```bash
cd ~/lerobot
uv run python to_lerobot_groot.py <raw_path> local/task6_franka_v5 --fps 10
```

### Training

```bash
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

About 80 minutes on one RTX PRO 6000 Blackwell.

---

## 9. Samples

`docs/samples/` contains key frames from `ep_014` — 54 frames, grasp at step 24,
release at step 53, grasp height 0.084 m, close to the dataset mean (0.0875).

### Full sequence

**1. Scene layout (step 0, third)**

Two black bowls (on the stove / on the desk), cookie box, plate, small bowl.
The target is the bowl next to the cookie box.

![Scene layout](samples/third_00000.png)

**2. Approach (step 16, wrist)**

The target bowl beside the cookie box enters the view below the gripper.
Task6's spatial relation is directly visible.

![Approach](samples/wrist_00016.png)

**3. Grasp (step 24, wrist)**

![Grasp](samples/wrist_00024.png)

**4. Transport (step 38, third)**

![Transport](samples/third_00038.png)

**5. Placement complete (step 53, wrist)**

The bowl resting inside the plate.

![Placement](samples/wrist_00053.png)

### Full list

| step | third | wrist | Moment |
|---|---|---|---|
| 0 | `third_00000.png` | `wrist_00000.png` | Start pose |
| 16 | `third_00016.png` | `wrist_00016.png` | Descent · approach |
| 24 | `third_00024.png` | `wrist_00024.png` | Grasp |
| 38 | `third_00038.png` | `wrist_00038.png` | Transport |
| 53 | `third_00053.png` | `wrist_00053.png` | Placement complete |

### View characteristics

**The third view** shows overall scene composition, but the arm occludes the
desk centre while the robot is working (`00024`, `00038`).

**The wrist view** directly shows the task's spatial relation. In
`wrist_00016` and `wrist_00024`, the black bowl beside the cookie box appears
large directly beneath the gripper.

Placement is clearest in `wrist_00053`. In the third view, camera angle causes
the bowl and plate to overlap, making the outcome hard to judge.
