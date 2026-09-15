[English](TECHNICAL_GUIDE.md) | [한국어](TECHNICAL_GUIDE.ko.md)

# Technical Guide — GR00T N1.7 on Franka FR3

## 1. Goal and current state

Execute **LIBERO-Spatial Task6 (index 6)** on a physical FR3.

```text
pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate
```

Two black bowls are in the scene. The core challenge is **spatial relational
grounding** — selecting the bowl next to the cookie box. The plate is the
destination, not the selection criterion.

### Current state

Stage definitions in `STAGES.md`. Category mapping:
`G=S1 | P=S2–S6 | T=S7–S8 | L=S9–S10`. S0 (initial state, sensor and
calibration validity) is tracked separately from policy failure.

| Stage | Sub-task | Baseline | 101 ep | **200 ep** |
|---|---|:---:|:---:|:---:|
| S1 | Target bowl selection from spatial instruction | ✗ | ✓ | ✓ |
| S2 | Approach target bowl | ✗ | ✓ | ✓ |
| S3 | Pre-grasp pose alignment | ✗ | △ | ✓ |
| S4 | Gripper insertion and contact | ✗ | △ | ✓ |
| S5 | Gripper closure and stable grasp | ✗ | △ 1/3 | ✓ |
| S6 | Lift object | ✗ | ✓ | ✓ |
| S7 | Clear support surface and obstacles | ✗ | ✓ | ✓ |
| S8 | Stable transport to plate | ✗ | ✓ | ✓ |
| **S9** | **Alignment and descent over plate** | ✗ | ✗ | **✓** |
| S10 | Gripper release and final settling | — | — | Out of scope |

The 200-episode model **completed S1–S9**. Repeatability (N-trial success rate)
has not yet been measured.

---

## 2. Invariant experimental principles

The principles established during the OpenVLA phase carry over unchanged.

Do **not** make Task6 succeed by manually encoding:

- target XYZ coordinates
- hand-written target trajectories
- task-specific Cartesian direction commands
- hard-coded bowl / plate / cookie-box positions
- overriding policy actions because a human knows where the target is
- a scripted pick-and-place sequence replacing the policy

**The GR00T action must remain the sole source of robot motion.**

### Boundary between harness and heuristic

Controller-level augmentation (harness) was required. Whether it is permissible
depends on **where the parameter came from**.

Permitted — safety and execution constraints **derived from training-data
statistics**:

```text
Z_FLOOR     = 0.070    from grasp-height distribution 0.0618–0.1043 (std 7.3 mm)
GRIP_TH     = 0.025    from gripper-width bimodal distribution + prediction range
CLOSE_WIDTH = 0.003    matched to post-grasp width 0.0036
GRIP_SETTLE = 2.0      compensates physical actuator latency (~1.4 s)
WS_X/Y/Z               robot safety bounds
```

Not permitted — values **derived from object positions in a specific trial**:

```text
OFF_Y = 0.036          "missed by 4 cm this run, so correct for it"  ← forbidden
fixing target y to a specific coordinate
```

`OFF_Y` correction was actually attempted; the error varied trial to trial so it
had no effect, and it is disallowed on principle regardless. State this
distinction explicitly when writing up.

**`GRIP_SETTLE` is particularly defensible.** It compensates the hardware delay
between the policy issuing a grasp command and the physical gripper closing.
It is independent of target position, and the problem exists only on real
hardware — not in simulation.

---

## 3. System architecture

```
GELLO teleoperation   ─┐
gello_collect_groot.py ├─ Robot PC (TITAN RTX)
groot_rollout.py      ─┘
        │  sshfs shared-file IPC
        ▼
groot_action_writer.py ─┐
lerobot_train          ─┴─ Server (RTX PRO 6000 Blackwell)
```

**Inference must run on the server.** The TITAN RTX is Turing-generation and
lacks bf16 hardware support, making the same model 27× slower.

```text
TITAN RTX            3536 ms
Blackwell 6000        130 ms   (denoise 4)
including sshfs RTT  1100 ms
```

Inference latency directly affects alignment stability. Locally (3.5 s) the
grasp-position jitter was 35 mm; on the server (1.1 s) it dropped to 14 mm.

Local fp16 conversion is counterproductive. `use_bf16` autocast is already
applied, so `policy.half()` only adds conversion overhead (3536 → 3626 ms).

### sshfs configuration

```bash
sshfs -o cache=no,attr_timeout=0,entry_timeout=0,auto_cache \
  user@<server>:/home/user/groot_ipc ~/groot_ipc
```

Without `cache=no` the round trip is 1.9 s. Temporary files must also live in
the same directory — writing to `/tmp` and renaming across sshfs fails with
`Invalid cross-device link`.

---

## 4. Action representation — the most important part

### Required format

```python
action[t] = [x, y, z, aa1, aa2, aa3]_{t+1}   # next frame's absolute TCP pose
action[t][6] = grip_width_{t+1}              # actual finger width (m)
```

```bash
--policy.use_relative_actions=true
--policy.relative_exclude_joints='["gripper"]'
```

### Why not deltas

GR00T takes absolute actions and relativizes them **internally**.

```python
# src/lerobot/processor/relative_action_processor.py
def to_relative_actions(actions, state, mask):
    """relative = action - state (for masked dims)"""
```

Pre-computing deltas and training with `use_relative_actions=false` causes
double processing, destroying inter-chunk consistency.

| | Intra-chunk cosine | Chunk-boundary cosine |
|---|---|---|
| Delta + relative=false | 0.614 | **-0.798** |
| Delta + reduced SCALE | 0.406 | **-0.982** |
| Absolute + relative=true | **0.963** | **+0.020** |

Isaac-GR00T's `getting_started/real_world_deployment.md` classifies this symptom
as **Case B: inter-chunk jitter** and prescribes
`State-relative Action Prediction`. If the rollout oscillates laterally, read
that document first.

### Why gripper width in metres

With `relative_exclude_joints=["gripper"]`, the gripper stays absolute. The
other dimensions land around 0.01 after relativization; a ±1 gripper differs by
100× in scale and the model never learns CLOSE (predictions are all `0.000`).

Matching the unit used in `state` brought loss from 0.033 → 0.021 and made
CLOSE/OPEN cleanly separable.

### Do not store actions at collection time

`meta.json` keeps only absolute TCP values; actions are constructed during
conversion. Changing the action format requires no re-collection. This design
allowed the same 101 episodes to be reused across two action-format changes.

---

## 5. Inference preprocessing must match training

When calling the policy directly, reproduce the training dataloader's
conditions exactly. Omitting this inflates reproduction error 5×
(0.032 → 0.17 m).

```python
ds = LeRobotDataset(REPO, return_uint8=True)        # ← not float
for k in ds.meta.camera_keys:
    ds.meta.stats.setdefault(k, {})
    for st, v in IMAGENET_STATS.items():            # ← inject ImageNet stats
        ds.meta.stats[k][st] = torch.tensor(v, dtype=torch.float32)

pre, post = make_groot_pre_post_processors_from_pretrained(
    cfg, CKPT, dataset_meta=ds.meta)                # ← dataset_meta required
```

The rollout policy server (`groot_action_writer.py`) needs the same treatment.

### Axis-angle sign canonicalization

Converting the physical quaternion to axis-angle yields `-3.06` while the
training data holds `+3.10`. Physically the same rotation, numerically 6.2 apart.

Both the converter and the rollout adapter need identical canonicalization.

```python
REF_AA = np.array([3.1048, -0.0934, 0.0065])   # ref_axis_angle from norm_stats.json

def canon_axis_angle(aa, ref=REF_AA):
    n = np.linalg.norm(aa)
    if n < 1e-9:
        return aa
    alt = aa * (n - 2.0 * np.pi) / n
    return aa if np.linalg.norm(aa - ref) <= np.linalg.norm(alt - ref) else alt
```

---

## 6. Chunked execution and gripper control

### The model predicts "open now, close shortly"

Querying a chunk with the robot held at the grasp position shows the gripper
value decreasing **within** the chunk.

```text
step 0: 0.0361    step 4: 0.0360
step 1: 0.0377    step 5: 0.0308
step 2: 0.0362    step 6: 0.0260
step 3: 0.0363    step 7: 0.0158   ← CLOSE
```

Executing only the first 3 steps (`KEXEC=3`) means that window is entirely OPEN,
and re-prediction follows immediately — **the CLOSE signal is never executed.**

**Fix**: use only the leading steps for position, but scan the whole chunk for
the gripper.

```python
look = chunk[k:k + GRIP_LOOKAHEAD, 6]
raw_want = "CLOSE" if float(look.min()) < GRIP_CLOSE_TH else "OPEN"
```

### The physical gripper moves 1.4 s after the command

This was the longest-standing failure cause. The fingers do not close
immediately, but the policy begins the next motion (lifting) in the meantime.

```text
step 197  z 0.0839  grip 0.0401  ← CLOSE command
step 204  z 0.0872  grip 0.0297  ← fingers start moving (7 steps later)
step 211  z 0.1142  grip 0.0003  ← fully closed, but now 3 cm above the bowl
```

`grip_width` of 0.0003 means an empty gripper closed (training data: 0.0036).
**The robot lifted before grasping.**

**Fix**: hold the robot still after issuing CLOSE.

```python
if want == "CLOSE" and GRIP_SETTLE > 0:
    node.cmd = [0.0, 0.0, 0.0]
    t_s = time.time()
    while time.time() - t_s < GRIP_SETTLE:
        node.send()
        rclpy.spin_once(node, timeout_sec=0.01)
    print(f"  grip_width {node.grip:.4f}")
```

Printing `grip_width` after the 2 s wait immediately reveals whether the grasp
succeeded — around 0.028 means the bowl is held, 0.0003 means an empty gripper.

**Additionally, suppress ascent when CLOSE is imminent.**

```python
if (node.gripper == "OPEN" and v[2] > 0
        and float(chunk[k:k+GRIP_LOOKAHEAD, 6].min()) < GRIP_CLOSE_TH * PRESTOP_K):
    v[2] = 0.0
```

### CLOSE signals were intermittent (101-episode era)

With the 101-episode model, CLOSE signals appeared one frame at a time and
requiring two consecutive hits prevented any transition. The 200-episode model
raised gripper classification to 95 %, largely eliminating this.

```python
need = GRIP_HOLD if raw_want == "CLOSE" else GRIP_HOLD * GRIP_OPEN_MULT
```

`GRIP_HOLD=1` makes closing easy; `GRIP_OPEN_MULT` makes reopening hard.
**The policy tends to keep emitting OPEN right after a grasp, so
`GRIP_OPEN_MULT=30` was required.** At 8 the gripper released after 12 steps and
dropped the bowl.

---

## 7. Rollout harness parameters

The configuration used for full-sequence success:

```bash
DRY_RUN=0 YFLIP=0 \
  GAIN=0.03 MINCMD=0.25 MIN_ERR=0.012 \
  GAIN_HOLD=0.08 MINCMD_HOLD=0.45 \
  GRIP_TH=0.025 GRIP_Z_MAX=0.095 GRIP_LOOK=8 \
  GRIP_HOLD=1 GRIP_OPEN_MULT=30 GRIP_SETTLE=2.0 \
  KEXEC=3 MAXCMD=1.0 MAXNORM=1.2 MAXSTEPS=300 \
  STALL_N=60 STALL_MM=20 \
  Z_FLOOR=0.070 Z_SLOW=0.16 Z_SLOW_CMD=0.08 \
  python3 groot_rollout.py
```

| Parameter | Value | Role |
|---|---|---|
| `YFLIP` | **0** | GR00T needs no Y flip (OpenVLA used 1) |
| `GAIN` | 0.03 | 3 % of remaining distance per step during approach |
| `MINCMD` | 0.25 | Minimum command to escape the deadzone |
| `MIN_ERR` | 0.012 | Below this error, skip minimum command (allow stopping) |
| `GAIN_HOLD` / `MINCMD_HOLD` | 0.08 / 0.45 | Post-grasp transport only |
| `GRIP_TH` | 0.025 | Target-width threshold (m) — set from the prediction range |
| `GRIP_Z_MAX` | 0.095 | Allow CLOSE only below this height |
| `GRIP_LOOK` | 8 | Scan 8 chunk steps ahead for CLOSE |
| `GRIP_HOLD` | 1 | One hit suffices for CLOSE transition |
| `GRIP_OPEN_MULT` | **30** | 30 consecutive hits needed to reopen |
| `GRIP_SETTLE` | **2.0** | Hold still after CLOSE [s] |
| `PRESTOP_K` | 1.4 | Multiplier for imminent-CLOSE ascent suppression |
| `KEXEC` | 3 | Execute 3 leading chunk steps, then re-predict |
| `Z_FLOOR` | 0.070 | Suppress descent below this (does not terminate) |
| `Z_SLOW` / `Z_SLOW_CMD` | 0.16 / 0.08 | Limit descent speed at low altitude |
| `STALL_N` / `STALL_MM` | 60 / 20 | Auto-terminate on stall detection |

> `Z_FLOOR` must account for per-step travel (up to 30 mm). The check uses the
> current height **before** sending the command, so leave headroom. Without
> `Z_SLOW`, setting `Z_FLOOR=0.080` still reaches 0.059.

> Reset the stall counter on gripper transitions (`hist.clear()`). Otherwise the
> counter accumulated while waiting at the grasp position terminates the rollout
> immediately after grasping.

### Controller constants

```cpp
k_position_scale_               = 0.05
k_max_linear_velocity_mps_      = 0.060   // 60 mm/s
k_max_linear_acceleration_mps2_ = 0.080   // 80 mm/s²
```

At 100 mm/s + 200 mm/s²,
`cartesian_motion_generator_joint_acceleration_discontinuity` occurs.
Rotation commands are discarded by the controller via `setZero()`, so the
adapter does not send them.

---

## 8. Training-data reference values

200 episodes / 11,381 frames.

| Quantity | mean | min | max | std |
|---|---|---|---|---|
| Grasp x | 0.6774 | 0.5463 | 0.7820 | 0.0574 |
| Grasp y | 0.0649 | -0.1112 | 0.2561 | 0.0696 |
| **Grasp z** | **0.0875** | **0.0618** | **0.1043** | **0.0073** |
| Release x | 0.6581 | 0.4820 | 0.8112 | 0.0970 |
| Release y | 0.0607 | -0.1212 | 0.2874 | 0.1014 |
| Release z | 0.1052 | 0.0688 | 0.1644 | 0.0116 |
| Post-grasp grip_width | 0.0036 | 0.0027 | 0.0084 | — |

Other:

```text
Episode length      mean 20.2 s (15.9 – 31.9)
z < 0.13 frames     65.2 %
Per-step TCP travel mean 9–12 mm, p95 40–45 mm (10 Hz)
Pre-grasp dwell     12–18 steps stationary
CLOSE frame ratio   49.7 %
```

> **Grasp z has a very small standard deviation (7.3 mm)** because bowl geometry
> determines it. `Z_FLOOR` is derived from this distribution.
>
> **Release position, in contrast, has std 97 mm** — the plate was moved every
> trial. The population-mean x change from grasp to release is only -19 mm.
> Do not generalize a single episode (`ep_050` showed -176 mm) as a dataset
> property.

### Camera brightness

| | Overall mean | Channels [R, G, B] |
|---|---|---|
| third | 163.0 | [147.3, 171.4, 170.3] |
| wrist | 133.4 | [126.4, 136.0, 137.9] |

> Use the **whole-episode average**. A single frame biases the result (the grasp
> moment is dark because the bowl fills the view). Setting the wrist target to
> 85 from a single frame once produced a 48-point mismatch against the true
> average of 133.

Exposure values shift with lighting. Verify with `check_bright.py` before
collection and rollout, and **reconfigure every time the cameras restart.**
Within ±10 of target is sufficient.

---

## 9. Bring-up order

Verify one layer at a time.

### Step 1 — cameras

```bash
./scripts/start_cameras.sh
./scripts/set_camera.sh
python3 scripts/check_bright.py
```

### Step 2 — offline precision check (no robot needed)

```bash
# server
uv run python diag_offline.py
```

Reports checkpoint comparison, denoising sweep, per-axis error, and
grasp/approach region error. **Evaluate on 60+ frames** — results from 6–8
frames are unreliable (the same model measured 32 mm and 71 mm).

### Step 3 — policy server (server)

```bash
CKPT=outputs/task6_v7/checkpoints/012000/pretrained_model \
STATS_REPO=local/task6_franka_v5 DENOISE=4 \
uv run python groot_action_writer.py
```

`stats from <repo>` in the output confirms normalization stats were applied.

### Step 4 — DRY_RUN

```bash
DRY_RUN=1 TAG=chk YFLIP=0 KEXEC=3 MAXSTEPS=12 python3 scripts/groot_rollout.py
```

Check that `policy_action` holds **absolute coordinates** (e.g.
`[0.66, 0.008, 0.237]`). Small values like `[-0.1, 0.2, -0.8]` indicate a broken
action representation.

### Step 5 — live rollout

Use the configuration in §7.

---

## 10. Debugging decision tree

### The rollout oscillates laterally

Measure chunk cosine first.

```python
a0, a1 = cmd[:-1], cmd[1:]
cos = (a0*a1).sum(1) / (norm(a0)*norm(a1))
same = seq[:-1] == seq[1:]
print("intra", cos[same].mean(), " boundary", cos[~same].mean())
```

| Intra | Boundary | Diagnosis |
|---|---|---|
| Low | Low | Case A — model output itself is unstable |
| High | **Negative** | Case B — action representation problem. See §4 |
| High | High | Chunks are fine. Look at the control layer |

### The gripper never closes

Log `grip_look_min` and compare against the threshold. Check in order:

1. Is the chunk lookahead active (`GRIP_LOOK`)? — §6
2. Is the threshold appropriate? **Set it from the prediction range.** With the
   200-episode model `look_min` ranged 0.022–0.036 and `GRIP_TH=0.020` never
   triggered; 0.025 fixed it
3. Is `GRIP_HOLD` too large?
4. Did the robot actually reach the grasp position? If not, refusing to close is
   correct behaviour

### The gripper closes but misses the bowl

Check the `grip_width` printed by `GRIP_SETTLE`.

```text
around 0.0280   normal grasp
0.0003          empty gripper — the robot lifted while closing
```

For an empty gripper, increase `GRIP_SETTLE` or suppress ascent earlier with
`PRESTOP_K`. See §6.

### The gripper reopens right after grasping

The policy tends to keep emitting OPEN after a grasp. Raise `GRIP_OPEN_MULT`.
Going from 8 to 30 resolved it.

### Stall detection fires right after grasping

The stall counter accumulated while waiting at the grasp position. Check that
`hist.clear()` runs on gripper transitions.

### No transport after grasping

Check `grip_width` first. Around 0.0036 means a proper grasp; above 0.01 means
an empty gripper, which invalidates everything downstream.

If the grasp was good but the robot hovers in place, **check whether the plate
is in view.** Without the plate in the wrist view after grasping, the policy has
no basis for choosing a destination.

### Training loss is low but reproduction error is high

Preprocessing mismatch. See §5. Missing `dataset_meta` or `return_uint8=True`
turns 0.032 m into 0.17 m.

### Same configuration, different results each run

This is expected. Policy output is stochastic (std 3–8 mm over 8 queries of the
same observation) and accumulates during rollout. **Never judge from a single
trial.**

---

## 11. Effect of data scaling (key result)

Offline reproduction error on 60 frames of training data.

| | 101 ep / 6000 step | **200 ep / 12000 step** | Change |
|---|---|---|---|
| \|xyz\| mean | 62.3 mm | **49.5 mm** | -21 % |
| median | 35.9 | **28.3** | -21 % |
| x | 44.5 | **35.3** | -21 % |
| y | 24.5 | **17.4** | -29 % |
| z | 17.4 | 16.7 | -4 % |
| Gripper accuracy | 81.7 % | **95.0 %** | |
| CLOSE hits | 20/30 | **35/36** | |

**The reversal in the grasp region matters most.**

| | 101 ep | 200 ep |
|---|---|---|
| Grasp region (z < 0.13) | 67–76 mm | **42.8–48.4 mm** |
| Approach region (z ≥ 0.13) | 49–63 mm | 58.3–64.9 mm |

With 101 episodes, error grew closer to the bowl. With 200 it shrinks.
Precision improved exactly where it is needed, and this is what produced the
physical grasp success.

**Denoising steps do not improve position precision.**

| denoise | \|xyz\| | Time | Gripper |
|---|---|---|---|
| 4 | **51.1 mm** | **132 ms** | 36/36 |
| 16 | 52.6 | 339 ms | 36/36 |
| 32 | 55.6 | 634 ms | 36/36 |

With the 200-episode model, 4 is both fastest and most accurate. At the
101-episode stage 16 was better for gripper classification (90 % vs 78 %);
that advantage has disappeared.

---

## 12. Ruled-out hypotheses

All of the following were attempted and failed to resolve the precision problem.
**Only data scaling worked.**

```text
Camera brightness matching   No effect even when matched to training data
KEXEC 1 / 3 / 4 / 8 / 40     1 is counterproductive (first chunk step ascends)
GAIN 0.03 – 1.0              Meaningless when the target itself oscillates
MINCMD / MIN_ERR             Increasing degrades approach precision
denoising 4 / 16 / 32        No position improvement
Training steps 2000–12000    Differences within measurement noise
Fixed offset OFF_Y           Error varies per trial; disallowed on principle
Local fp16                   bf16 autocast already applied; counterproductive
```

### Confirmed facts

```text
The policy performs visual recognition and generalization
    Moving the bowl left/right shifts the target to +0.026 / -0.033
Model output is stable
    std 3–8 mm over 8 queries of the same observation
Inference latency directly affects alignment stability
    3.5 s → 1.1 s reduced jitter from 35 mm → 14 mm
```

---

## 13. Open work

**Success-rate measurement.** Full-sequence success is confirmed, but no
N-trial success rate exists. 10–50 rollouts are needed to quantify it.

**Jitter during approach.** Commands spike when crossing the `Z_SLOW` boundary
(0.16). Lowering the boundary (`Z_SLOW=0.11`) and relaxing the limit
(`Z_SLOW_CMD=0.15`) may help, but this is unverified.

**Temporal ensemble.** Averaging same-timestep predictions across chunks would
reduce variance. Adapter-side change only, no retraining.

**Position control.** Switching from velocity commands to Cartesian pose
control. May relate to x error being twice y error (35 vs 17 mm).

**Depth observations.** The D405 is RGB-D but only colour is used. GR00T's
depth-input support must be confirmed first.

---

## 14. Collection notes

### Controller switching

GELLO (`joint_impedance_controller`) and rollout
(`openvla_cartesian_velocity_controller`) claim the same command interface.
They cannot run simultaneously.

### Pose alignment

Before activation, bring J2, J4, and J6 within **15°** and activate **while
holding the leader arm**. Above 25° a `power_limit_violation` reflex triggers.
GELLO's J2 sags under gravity and drops to its limit if released.

Gains are halved from the original 240.

```yaml
k_gains: [120, 120, 120, 120, 50, 30, 10]
```

### Episode flow

```text
1 → approach → descend → align (12–18 step dwell) → grasp → transport
→ release → 2 → (outside recording) return leader arm → rearrange objects
```

Always return after saving.

### Quality control

Close precisely on the bowl centre. Discard episodes where the bowl was caught
at the edge or pushed while grasping. Vary bowl position **in depth as well** —
x error is the largest.

---

## 15. Known infrastructure issues

```text
RT kernel not booted
    communication_constraints_violation occurs intermittently under GPU load
    Frequency decreased after moving inference to the server

third camera USB dropout
    Both D405 units share a hub. Reconnect when "관측 부족: third" appears

Checkpoint disk usage
    25 GB each (pretrained_model 12 + training_state 13)
    Training has been interrupted by a full disk. training_state is not needed
    for inference

GPU memory
    Policy server and diagnostic script cannot run concurrently.
    GR00T 3B requires about 13 GB
```

---

## 16. Rules for continued debugging

**Change one layer at a time.**

```text
1. Action representation / data format
2. Inference preprocessing (normalization stats, dtype)
3. Chunk execution (KEXEC, GRIP_LOOK)
4. Gripper timing (GRIP_SETTLE, PRESTOP_K, GRIP_OPEN_MULT)
5. Control layer (GAIN, MINCMD, Z_FLOOR)
6. Object placement / camera conditions
```

**Make measurement trustworthy first.** The largest time sink in this project
was forming and discarding hypotheses based on faulty measurements.

```text
32 mm from 6–8 frames      →  71 mm on 60 frames
-176 mm from ep_050 alone  →  -19 mm across 200 episodes
```

**Do offline whatever can be done offline** before moving the robot.
`diag_offline.py` exists for this.

**And suspect physical hardware latency.** This class of problem does not exist
in simulation. The 1.4 s gripper actuator delay took longest to find; until then
the policy and the data were the suspects.
