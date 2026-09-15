[English](TECHNICAL_GUIDE.md) | [한국어](TECHNICAL_GUIDE.ko.md)

# 기술 가이드 — GR00T N1.7 on Franka FR3

## 1. 목표와 현재 상태

**LIBERO-Spatial Task6 (index 6)** 를 실물 FR3에서 수행한다.

```text
pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate
```

검은 그릇이 둘 있는 장면에서 **쿠키박스 옆 그릇**을 선택하는 공간 관계
그라운딩이 핵심이다. 접시는 목적지일 뿐 선택 기준이 아니다.

### 도달한 지점

단계 정의는 `STAGES.md` 참조. 분류 연결은 `G=S1 | P=S2–S6 | T=S7–S8 | L=S9–S10`이며,
S0(초기 상태·센서·캘리브레이션 유효성)은 정책 실패와 별도로 집계한다.

| 단계 | Sub-task | Baseline | 101 ep | **200 ep** |
|---|---|:---:|:---:|:---:|
| S1 | 공간 지시 기반 목표 그릇 선택 | ✗ | ✓ | ✓ |
| S2 | 목표 그릇 접근 | ✗ | ✓ | ✓ |
| S3 | Pre-grasp 자세 정렬 | ✗ | △ | ✓ |
| S4 | 그리퍼 삽입 및 접촉 | ✗ | △ | ✓ |
| S5 | 그리퍼 폐쇄 및 안정 파지 | ✗ | △ 1/3 | ✓ |
| S6 | 물체 들어 올리기 | ✗ | ✓ | ✓ |
| S7 | 지지면·장애물에서 안전하게 이탈 | ✗ | ✓ | ✓ |
| S8 | 접시까지 안정적으로 이송 | ✗ | ✓ | ✓ |
| **S9** | **접시 위 정렬 및 하강** | ✗ | ✗ | **✓** |
| S10 | 그리퍼 해제 및 최종 안정화 | — | — | 평가 대상 외 |

200판 학습 모델로 **S1–S9 전 구간을 완주**했다.
재현성 측정(N회 반복 성공률)은 아직 남아 있다.

---

## 2. 바뀌지 않는 실험 원칙

OpenVLA 단계에서 세운 원칙을 그대로 유지한다.

다음을 수동으로 인코딩해 Task6를 성공시키지 않는다.

- 목표 XYZ 좌표
- 손으로 쓴 목표 궤적
- 태스크 전용 Cartesian 방향 명령
- 그릇 / 접시 / 쿠키박스의 하드코딩된 위치
- 사람이 목표 위치를 안다는 이유로 정책 액션을 덮어쓰는 것
- 정책을 대체하는 스크립트 pick-and-place 시퀀스

**GR00T 액션이 로봇 운동의 유일한 출처여야 한다.**

### 하네스와 휴리스틱의 경계

이 실험에서는 컨트롤러 계층 보강(harness)이 필요했다. 허용 여부는
**파라미터가 어디서 왔는가**로 판단한다.

허용되는 것 — **학습 데이터 통계에서 유도**된 안전/실행 제약:

```text
Z_FLOOR     = 0.070    파지 고도 분포 0.0618–0.1043 (std 7.3 mm) 에서 유도
GRIP_TH     = 0.025    그리퍼 폭 이진 분포 + 실제 예측 분포에서 결정
CLOSE_WIDTH = 0.003    파지 후 폭 0.0036 에 정합
GRIP_SETTLE = 2.0      실물 그리퍼 액추에이터 지연(약 1.4 s)에 대응
WS_X/Y/Z               로봇 안전 경계
```

허용되지 않는 것 — **특정 시행의 물체 위치에서 유도**된 값:

```text
OFF_Y = 0.036          "이번 판에서 4 cm 빗나갔으니 보정" ← 금지
목표 y 를 특정 좌표로 고정
```

실제로 `OFF_Y` 보정을 시도했으나 오차가 시행마다 변동해 효과가 없었고,
원칙상으로도 사용할 수 없다. 논문에 쓸 때 이 구분을 명시한다.

**`GRIP_SETTLE`은 특히 정당하다.** 정책이 파지 명령을 낸 시점과 실물
그리퍼가 실제로 닫히는 시점 사이의 하드웨어 지연을 보상하는 것이며,
목표 위치와 무관하다. 시뮬레이터에는 없고 실물에만 있는 문제다.

---

## 3. 시스템 구조

```
GELLO 텔레오퍼레이션 ─┐
gello_collect_groot.py ├─ 로봇 PC (TITAN RTX)
groot_rollout.py      ─┘
        │  sshfs 공유 파일 IPC
        ▼
groot_action_writer.py ─┐
lerobot_train          ─┴─ 서버 (RTX PRO 6000 Blackwell)
```

**추론은 반드시 서버에서 한다.** TITAN RTX는 Turing 세대라 bf16 하드웨어
지원이 없고, 같은 모델이 27배 느리다.

```text
TITAN RTX            3536 ms
Blackwell 6000        130 ms   (denoise 4)
sshfs 왕복 포함      1100 ms
```

추론 지연은 정렬 안정성에 직결된다. 로컬(3.5 s)에서는 파지 위치 흔들림이
35 mm였고, 서버(1.1 s)에서는 14 mm로 줄었다.

로컬 fp16 변환은 역효과다. `use_bf16` autocast가 이미 적용돼 있어
`policy.half()`는 변환 오버헤드만 추가한다(3536 → 3626 ms).

### sshfs 설정

```bash
sshfs -o cache=no,attr_timeout=0,entry_timeout=0,auto_cache \
  user@<서버>:/home/user/groot_ipc ~/groot_ipc
```

`cache=no` 없이는 왕복이 1.9 s. 임시 파일도 같은 디렉토리에 만들어야 한다.
`/tmp`에 쓰고 sshfs로 rename하면 `Invalid cross-device link`로 실패한다.

---

## 4. 액션 표현 — 가장 중요한 부분

### 반드시 이 형식이어야 한다

```python
action[t] = [x, y, z, aa1, aa2, aa3]_{t+1}   # 다음 프레임의 절대 TCP 자세
action[t][6] = grip_width_{t+1}              # 실제 핑거 폭 (m)
```

```bash
--policy.use_relative_actions=true
--policy.relative_exclude_joints='["gripper"]'
```

### 왜 델타가 아닌가

GR00T는 절대 액션을 받아 **내부에서** 상대화한다.

```python
# src/lerobot/processor/relative_action_processor.py
def to_relative_actions(actions, state, mask):
    """relative = action - state (for masked dims)"""
```

델타를 미리 만들어 넣고 `use_relative_actions=false`로 학습하면 이중 처리가
되어 청크 간 일관성이 무너진다.

| | 청크 내부 코사인 | 청크 경계 코사인 |
|---|---|---|
| 델타 + relative=false | 0.614 | **-0.798** |
| 델타 + SCALE 축소 | 0.406 | **-0.982** |
| 절대 + relative=true | **0.963** | **+0.020** |

Isaac-GR00T `getting_started/real_world_deployment.md`가 이 증상을
**Case B: 청크 간 지터**로 분류하고 `State-relative Action Prediction`을
처방한다. 롤아웃이 좌우로 흔들리면 이 문서를 먼저 읽는다.

### 왜 그리퍼는 폭(m)인가

`relative_exclude_joints=["gripper"]`로 제외하면 그리퍼는 절대값으로 남는다.
나머지 차원은 상대화 후 0.01 수준인데 그리퍼만 ±1이면 스케일이 100배
차이 나고, 모델이 CLOSE를 학습하지 못한다(예측이 전부 `0.000`).

`state`와 같은 단위인 실제 폭으로 통일하면 loss 0.033 → 0.021,
CLOSE/OPEN 분리도 명확해진다.

### 수집 단계에서는 액션을 저장하지 않는다

`meta.json`에 TCP 절대값만 남기고 변환 단계에서 액션을 만든다. 형식을
바꿔도 재수집이 필요 없다. 실제로 이 설계 덕에 액션 표현을 두 번 바꾸면서도
101판을 그대로 재사용했다.

---

## 5. 추론 전처리 — 학습과 일치시켜야 한다

정책을 직접 호출할 때 학습 데이터로더와 동일한 조건을 만들어야 한다.
이것을 빠뜨리면 재현 오차가 5배 커진다(0.032 → 0.17 m).

```python
ds = LeRobotDataset(REPO, return_uint8=True)        # ← float 아님
for k in ds.meta.camera_keys:
    ds.meta.stats.setdefault(k, {})
    for st, v in IMAGENET_STATS.items():            # ← ImageNet 통계 주입
        ds.meta.stats[k][st] = torch.tensor(v, dtype=torch.float32)

pre, post = make_groot_pre_post_processors_from_pretrained(
    cfg, CKPT, dataset_meta=ds.meta)                # ← dataset_meta 필수
```

롤아웃 정책 서버(`groot_action_writer.py`)에도 같은 처리가 있어야 한다.

### axis-angle 부호 통일

실물 쿼터니언을 axis-angle로 바꾸면 `-3.06`이 나오는데 학습 데이터는
`+3.10`이다. 물리적으로 같은 회전이지만 수치는 6.2 차이다.

변환기와 롤아웃 어댑터 **양쪽에** 동일한 정규화가 있어야 한다.

```python
REF_AA = np.array([3.1048, -0.0934, 0.0065])   # norm_stats.json 의 ref_axis_angle

def canon_axis_angle(aa, ref=REF_AA):
    n = np.linalg.norm(aa)
    if n < 1e-9:
        return aa
    alt = aa * (n - 2.0 * np.pi) / n
    return aa if np.linalg.norm(aa - ref) <= np.linalg.norm(alt - ref) else alt
```

---

## 6. 청크 실행과 그리퍼 제어

### 모델은 "지금 열고 곧 닫아라"로 예측한다

파지 위치에 정지시킨 상태에서 청크를 질의하면 그리퍼 값이 청크 **내부에서**
감소한다.

```text
step 0: 0.0361    step 4: 0.0360
step 1: 0.0377    step 5: 0.0308
step 2: 0.0362    step 6: 0.0260
step 3: 0.0363    step 7: 0.0158   ← CLOSE
```

`KEXEC=3`으로 앞 3스텝만 실행하면 그 구간은 전부 OPEN이고, 곧바로
재예측하므로 **CLOSE 신호를 영영 실행하지 않는다.**

**해결**: 위치는 청크 앞부분만 쓰되 그리퍼는 청크 전체를 본다.

```python
look = chunk[k:k + GRIP_LOOKAHEAD, 6]
raw_want = "CLOSE" if float(look.min()) < GRIP_CLOSE_TH else "OPEN"
```

### 실물 그리퍼는 명령 후 1.4초 뒤에 움직인다

가장 오래 걸린 실패 원인이었다. CLOSE 명령을 보내도 핑거는 바로 닫히지
않는데, 정책은 그 사이 다음 동작(들어올리기)을 시작한다.

```text
step 197  z 0.0839  grip 0.0401  ← CLOSE 명령
step 204  z 0.0872  grip 0.0297  ← 핑거가 움직이기 시작 (7 step 뒤)
step 211  z 0.1142  grip 0.0003  ← 다 닫혔을 때는 볼보다 3 cm 위
```

`grip_width`가 0.0003이면 빈 그리퍼가 닫힌 것이다(학습 데이터 0.0036).
**파지 전에 들어올린 것이다.**

**해결**: CLOSE 명령 후 로봇을 정지시키고 기다린다.

```python
if want == "CLOSE" and GRIP_SETTLE > 0:
    node.cmd = [0.0, 0.0, 0.0]
    t_s = time.time()
    while time.time() - t_s < GRIP_SETTLE:
        node.send()
        rclpy.spin_once(node, timeout_sec=0.01)
    print(f"  grip_width {node.grip:.4f}")
```

2초 대기 후 `grip_width`를 출력하면 실제 파지 여부를 즉시 알 수 있다.
0.028 정도면 볼을 물었고, 0.0003이면 빈 그리퍼다.

**추가로 CLOSE 임박 시 상승을 억제**한다.

```python
if (node.gripper == "OPEN" and v[2] > 0
        and float(chunk[k:k+GRIP_LOOKAHEAD, 6].min()) < GRIP_CLOSE_TH * PRESTOP_K):
    v[2] = 0.0
```

### CLOSE 신호는 간헐적이다 (101판 시점)

101판 모델에서는 CLOSE 신호가 한 프레임씩 띄엄띄엄 나와 연속 2회를
요구하면 전환되지 않았다. 200판 모델에서는 그리퍼 분류가 95 %로 올라
이 문제가 크게 줄었다.

```python
need = GRIP_HOLD if raw_want == "CLOSE" else GRIP_HOLD * GRIP_OPEN_MULT
```

`GRIP_HOLD=1`로 닫기를 쉽게, `GRIP_OPEN_MULT`로 열기를 어렵게 한다.
**파지 직후 정책이 OPEN을 계속 내는 경향이 있어 `GRIP_OPEN_MULT=30`이
필요했다.** 8에서는 12 step 만에 풀려 볼을 떨어뜨렸다.

---

## 7. 롤아웃 하네스 파라미터

전 구간 성공 시 사용한 설정이다.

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

| 파라미터 | 값 | 역할 |
|---|---|---|
| `YFLIP` | **0** | GR00T는 Y 반전 없음 (OpenVLA는 1이었다) |
| `GAIN` | 0.03 | 접근 시 목표까지 거리의 3 %씩 |
| `MINCMD` | 0.25 | 데드존에 묻히지 않을 최소 명령 |
| `MIN_ERR` | 0.012 | 이 오차 이내면 최소 명령 미적용 (정지 허용) |
| `GAIN_HOLD` / `MINCMD_HOLD` | 0.08 / 0.45 | 파지 후 이송 전용 |
| `GRIP_TH` | 0.025 | 목표 폭 임계값 (m) — 예측 분포를 보고 정한다 |
| `GRIP_Z_MAX` | 0.095 | 이 고도 이하에서만 CLOSE 허용 |
| `GRIP_LOOK` | 8 | 청크 앞 8스텝까지 CLOSE 탐색 |
| `GRIP_HOLD` | 1 | CLOSE 전환에 1회면 충분 |
| `GRIP_OPEN_MULT` | **30** | 재개방에 30연속 필요 (파지 유지) |
| `GRIP_SETTLE` | **2.0** | CLOSE 후 정지 대기 [s] |
| `PRESTOP_K` | 1.4 | CLOSE 임박 시 상승 억제 판정 배수 |
| `KEXEC` | 3 | 청크 앞 3스텝 실행 후 재예측 |
| `Z_FLOOR` | 0.070 | 이 아래로 하강 명령 억제 (종료하지 않음) |
| `Z_SLOW` / `Z_SLOW_CMD` | 0.16 / 0.08 | 낮은 고도에서 하강 속도 제한 |
| `STALL_N` / `STALL_MM` | 60 / 20 | 정체 감지 후 자동 종료 |

> `Z_FLOOR`는 한 스텝 이동량(최대 30 mm)을 고려해야 한다. 체크는 명령 전송
> **전** 현재 고도로 하므로 목표보다 여유를 둬야 한다. `Z_SLOW` 없이
> `Z_FLOOR=0.080`으로 두면 0.059까지 내려간다.

> 그리퍼 전환 시 정체 카운터를 초기화해야 한다(`hist.clear()`). 그러지
> 않으면 파지 위치에서 대기하다 쌓인 카운터 때문에 파지 직후 종료된다.

### 컨트롤러 상수

```cpp
k_position_scale_               = 0.05
k_max_linear_velocity_mps_      = 0.060   // 60 mm/s
k_max_linear_acceleration_mps2_ = 0.080   // 80 mm/s²
```

100 mm/s + 200 mm/s²에서
`cartesian_motion_generator_joint_acceleration_discontinuity`가 발생한다.
회전 명령은 컨트롤러가 `setZero()`로 폐기하므로 어댑터에서 보내지 않는다.

---

## 8. 학습 데이터 기준값

200 에피소드 / 11,381 프레임.

| 항목 | mean | min | max | std |
|---|---|---|---|---|
| 파지 시점 x | 0.6774 | 0.5463 | 0.7820 | 0.0574 |
| 파지 시점 y | 0.0649 | -0.1112 | 0.2561 | 0.0696 |
| **파지 시점 z** | **0.0875** | **0.0618** | **0.1043** | **0.0073** |
| 배치 시점 x | 0.6581 | 0.4820 | 0.8112 | 0.0970 |
| 배치 시점 y | 0.0607 | -0.1212 | 0.2874 | 0.1014 |
| 배치 시점 z | 0.1052 | 0.0688 | 0.1644 | 0.0116 |
| 파지 후 grip_width | 0.0036 | 0.0027 | 0.0084 | — |

기타:

```text
에피소드 길이       mean 20.2 s (15.9 – 31.9)
z < 0.13 구간       65.2 %
스텝당 TCP 이동     mean 9–12 mm, p95 40–45 mm (10 Hz)
정렬 대기 구간      파지 전 12–18 step 정지
CLOSE 프레임 비율   49.7 %
```

> **파지 z의 표준편차가 7.3 mm로 매우 작다.** 볼 형상이 결정하기 때문이다.
> `Z_FLOOR` 값은 이 분포에서 유도한다.
>
> 반면 **배치 위치는 std 97 mm로 넓게 퍼져 있다.** 접시를 매 판 옮겼기
> 때문이다. 파지 → 배치 x 변화의 모집단 평균은 -19 mm에 불과하다.
> 개별 판(`ep_050`은 -176 mm)의 값을 데이터셋 특성으로 일반화하면 안 된다.

### 카메라 밝기

| | 전체 평균 | 채널 [R, G, B] |
|---|---|---|
| third | 163.0 | [147.3, 171.4, 170.3] |
| wrist | 133.4 | [126.4, 136.0, 137.9] |

> **에피소드 전체 평균**으로 잡는다. 특정 프레임 하나로 잡으면 편향된다
> (파지 순간은 볼이 화면을 가려 어둡다). 한 프레임만 보고 wrist 기준을 85로
> 잡았다가 실제 평균 133과 어긋난 적이 있다.

노출값은 조명에 따라 변한다. 수집·롤아웃 전 `check_bright.py`로 확인하고,
**카메라를 재시작할 때마다 다시 설정한다.** 목표 대비 ±10 이내면 충분하다.

---

## 9. 브링업 순서

한 번에 한 계층씩 확인한다.

### Step 1 — 카메라

```bash
./scripts/start_cameras.sh
./scripts/set_camera.sh
python3 scripts/check_bright.py
```

### Step 2 — 오프라인 정밀도 확인 (로봇 불필요)

```bash
# 서버
uv run python diag_offline.py
```

체크포인트 비교, denoising 스윕, 축별 오차, 파지/접근 구간 오차를 낸다.
**60 프레임 이상**으로 평가한다 — 6–8 프레임 결과는 신뢰할 수 없다
(같은 모델이 32 mm와 71 mm로 갈렸다).

### Step 3 — 정책 서버 (서버)

```bash
CKPT=outputs/task6_v7/checkpoints/012000/pretrained_model \
STATS_REPO=local/task6_franka_v5 DENOISE=4 \
uv run python groot_action_writer.py
```

`stats from <repo>`가 출력되면 정규화 통계가 적용된 것이다.

### Step 4 — DRY_RUN

```bash
DRY_RUN=1 TAG=chk YFLIP=0 KEXEC=3 MAXSTEPS=12 python3 scripts/groot_rollout.py
```

`policy_action`이 **절대 좌표**(예: `[0.66, 0.008, 0.237]`)로 나오는지 본다.
`[-0.1, 0.2, -0.8]` 같은 작은 값이면 액션 표현이 잘못된 것이다.

### Step 5 — 실제 롤아웃

7절 설정을 사용한다.

---

## 10. 디버깅 결정 트리

### 롤아웃이 좌우로 흔들린다

청크 코사인부터 잰다.

```python
a0, a1 = cmd[:-1], cmd[1:]
cos = (a0*a1).sum(1) / (norm(a0)*norm(a1))
same = seq[:-1] == seq[1:]
print("청크 내부", cos[same].mean(), " 경계", cos[~same].mean())
```

| 내부 | 경계 | 진단 |
|---|---|---|
| 낮음 | 낮음 | Case A — 모델 출력 자체가 불안정 |
| 높음 | **음수** | Case B — 액션 표현 문제. 4절 확인 |
| 높음 | 높음 | 청크는 정상. 제어 계층을 본다 |

### 그리퍼가 닫히지 않는다

`grip_look_min`을 로그에 남기고 임계값과 비교한다. 순서대로 확인한다.

1. 청크 전방을 보고 있는가 (`GRIP_LOOK`) — 6절
2. 임계값이 적절한가 — **예측 분포를 보고 정한다.** 200판 모델에서는
   `look_min`이 0.022–0.036 범위였고 `GRIP_TH=0.020`으로는 못 넘었다.
   0.025로 올려서 해결
3. `GRIP_HOLD`가 너무 큰가
4. 파지 위치에 실제로 도달했는가 — 위치가 안 맞으면 안 닫는 게 정상

### 그리퍼는 닫혔는데 볼을 못 잡는다

`GRIP_SETTLE` 출력의 `grip_width`를 본다.

```text
0.0280 근처   정상 파지
0.0003        빈 그리퍼 — 닫히는 동안 로봇이 올라갔다
```

빈 그리퍼면 `GRIP_SETTLE`을 늘리거나 `PRESTOP_K`로 상승을 더 일찍
억제한다. 6절 참조.

### 파지 직후 그리퍼가 다시 열린다

정책이 파지 후에도 OPEN을 내는 경향이 있다. `GRIP_OPEN_MULT`를 올린다.
8 → 30으로 해결했다.

### 파지 직후 정체 감지로 종료된다

파지 위치에서 대기하는 동안 정체 카운터가 쌓인 것이다. 그리퍼 전환 시
`hist.clear()`가 있는지 확인한다.

### 파지 후 이송하지 않는다

`grip_width`를 먼저 본다. 0.0036 근처면 제대로 잡은 것이고,
0.01 이상이면 헛잡음이다. 헛잡으면 그 뒤 판단이 전부 무의미하다.

제대로 잡았는데 제자리에서 맴돌면 **접시가 관측에 들어오는지** 확인한다.
파지 후 wrist 뷰에 접시가 없으면 정책이 목적지를 판단할 근거가 없다.

### 학습 loss는 낮은데 재현 오차가 크다

전처리 불일치다. 5절을 확인한다. `dataset_meta` 전달과
`return_uint8=True`가 빠지면 0.032 → 0.17 m가 된다.

### 같은 설정인데 결과가 매번 다르다

정상이다. 정책 출력에 무작위성이 있고(동일 관측 8회 표준편차 3–8 mm),
롤아웃에서 누적된다. **1회 측정으로 판단하지 않는다.**

---

## 11. 데이터 보강 효과 (핵심 결과)

오프라인 재현 오차(학습 데이터 60 프레임).

| | 101 ep / 6000 step | **200 ep / 12000 step** | 개선 |
|---|---|---|---|
| \|xyz\| mean | 62.3 mm | **49.5 mm** | -21 % |
| median | 35.9 | **28.3** | -21 % |
| x | 44.5 | **35.3** | -21 % |
| y | 24.5 | **17.4** | -29 % |
| z | 17.4 | 16.7 | -4 % |
| 그리퍼 정확도 | 81.7 % | **95.0 %** | |
| CLOSE 적중 | 20/30 | **35/36** | |

**파지 구간의 역전이 가장 중요하다.**

| | 101 ep | 200 ep |
|---|---|---|
| 파지 구간 (z < 0.13) | 67–76 mm | **42.8–48.4 mm** |
| 접근 구간 (z ≥ 0.13) | 49–63 mm | 58.3–64.9 mm |

101판에서는 볼에 가까울수록 오차가 커졌는데, 200판에서는 반대로 작아진다.
정밀도가 필요한 구간에서 좋아졌고, 이것이 실물 파지 성공으로 이어졌다.

**denoising step은 위치 정밀도를 개선하지 않는다.**

| denoise | \|xyz\| | 시간 | 그리퍼 |
|---|---|---|---|
| 4 | **51.1 mm** | **132 ms** | 36/36 |
| 16 | 52.6 | 339 ms | 36/36 |
| 32 | 55.6 | 634 ms | 36/36 |

200판 모델에서는 4가 가장 빠르면서 가장 정확하다. 101판 시점에는
16이 그리퍼 분류에 유리했으나(90 % vs 78 %) 이제 차이가 없다.

---

## 12. 배제된 가설

아래는 모두 시도했으나 정밀도 문제를 해결하지 못했다.
**데이터 보강만이 효과가 있었다.**

```text
카메라 밝기 정합             학습 데이터와 일치시켜도 동일
KEXEC 1 / 3 / 4 / 8 / 40     1은 역효과(청크 첫 스텝이 상승 궤적)
GAIN 0.03 ~ 1.0              목표 자체가 흔들리면 무의미
MINCMD / MIN_ERR             키우면 접근 정밀도 저하
denoising 4 / 16 / 32        위치 개선 없음
학습 스텝 2000–12000         재현 오차 차이 측정 노이즈 범위
고정 오프셋 보정 OFF_Y       오차가 시행마다 변동, 원칙상으로도 금지
로컬 fp16                    bf16 autocast 이미 적용, 역효과
```

### 확인된 사실

```text
정책은 시각 인식·일반화를 한다
    볼을 좌우로 옮기면 목표가 +0.026 / -0.033 으로 따라 이동
모델 출력은 안정적이다
    동일 관측 8회 표준편차 3–8 mm
추론 지연은 정렬 안정성에 직결된다
    3.5 s → 1.1 s 로 흔들림 35 mm → 14 mm
```

---

## 13. 남은 과제

**성공률 측정.** 전 구간 성공은 확인했으나 N회 반복 성공률이 없다.
10–50회 롤아웃으로 정량화해야 한다.

**접근 중 움찔거림.** `Z_SLOW` 경계(0.16)를 오갈 때 명령이 튄다.
경계를 낮추고(`Z_SLOW=0.11`) 제한을 완화(`Z_SLOW_CMD=0.15`)하면
완화될 것으로 보이나 검증되지 않았다.

**Temporal ensemble.** 여러 청크의 같은 시점 예측을 평균해 변동을 줄인다.
어댑터 수정만으로 가능하고 재학습이 필요 없다.

**Position 제어 전환.** 속도 명령에서 Cartesian pose 제어로. x 오차가
y의 두 배(35 vs 17 mm)인 것과 연결될 수 있다.

**Depth 관측 추가.** D405는 RGB-D인데 컬러만 쓰고 있다. GR00T의 depth
지원 확인이 선행되어야 한다.

---

## 14. 수집 시 주의사항

### 컨트롤러 전환

GELLO(`joint_impedance_controller`)와 롤아웃
(`openvla_cartesian_velocity_controller`)은 같은 명령 인터페이스를 점유한다.
동시 사용 불가.

### 자세 정합

활성화 전 J2·J4·J6 차이를 **15° 이내**로 맞추고 리더암을 **잡은 상태로**
활성화한다. 25° 이상이면 `power_limit_violation` 리플렉스가 발생한다.
GELLO J2는 중력으로 처지므로 손을 놓으면 리밋까지 내려간다.

게인은 원본 240에서 절반으로 낮춘 상태다.

```yaml
k_gains: [120, 120, 120, 120, 50, 30, 10]
```

### 에피소드 흐름

```text
1 → 접근 → 하강 → 정렬(12~18 step 대기) → 파지 → 이송 → 놓기 → 2
→ (기록 밖에서) 리더암 복귀 → 물체 재배치
```

복귀는 반드시 저장 이후에 한다.

### 품질 관리

볼 중앙에 정확히 맞춰 닫는다. 가장자리를 잡거나 밀면서 잡은 판은 폐기한다.
볼 위치를 **앞뒤로도** 다양하게 둔다 — x 오차가 가장 크다.

---

## 15. 알려진 인프라 문제

```text
RT 커널 미부팅
    GPU 부하가 높을 때 communication_constraints_violation 간헐 발생
    추론을 서버로 옮긴 뒤 빈도 감소

third 카메라 USB 단절
    두 D405가 동일 허브에 연결. "관측 부족: third" 가 뜨면 재연결

체크포인트 디스크
    하나가 25 GB (pretrained_model 12 + training_state 13)
    디스크가 차서 학습이 중단된 적 있음. training_state 는 추론에 불필요

GPU 메모리
    정책 서버와 진단 스크립트 동시 실행 불가. GR00T 3B 로드에 약 13 GB
```

---

## 16. 계속 디버깅할 때의 규칙

**한 번에 한 계층만 바꾼다.**

```text
1. 액션 표현 / 데이터 형식
2. 추론 전처리 (정규화 통계, dtype)
3. 청크 실행 방식 (KEXEC, GRIP_LOOK)
4. 그리퍼 타이밍 (GRIP_SETTLE, PRESTOP_K, GRIP_OPEN_MULT)
5. 제어 계층 (GAIN, MINCMD, Z_FLOOR)
6. 물체 배치 / 카메라 조건
```

**측정을 먼저 신뢰할 수 있게 만든다.** 이 실험에서 가장 많은 시간을
쓴 것은 잘못된 측정에 근거해 가설을 세우고 폐기한 과정이었다.

```text
6–8 프레임으로 32 mm  →  60 프레임에서 71 mm
ep_050 한 판으로 -176 mm  →  200판 평균 -19 mm
```

**로봇을 움직이기 전에 오프라인으로 확인할 수 있는 것은 오프라인에서 한다.**
`diag_offline.py`가 그 목적이다.

**그리고 실물 하드웨어의 지연을 의심한다.** 시뮬레이터에는 없는 문제다.
그리퍼 액추에이터 1.4초 지연을 찾는 데 가장 오래 걸렸고, 그 전까지는
정책이나 데이터를 의심했다.
