[English](DATASET.md) | [한국어](DATASET.ko.md)

# Dataset — Task6 FR3 GELLO Demonstrations

GELLO 텔레오퍼레이션으로 수집한 Franka FR3 실물 시연 데이터.
GR00T N1.7 파인튜닝에 사용했다.

```
Task: pick up the black bowl next to the cookie box and place it on the plate
```

---

## 1. 규모

| 항목 | 값 |
|---|---|
| 에피소드 | 200 |
| 프레임 | 11,381 |
| 수집 주기 | 10 Hz |
| 에피소드 길이 | mean 20.2 s (15.9 – 31.9) |
| 원본 크기 | 11 GB (PNG) |
| LeRobot v3.0 | 80 MB (AV1 인코딩, 약 140배 압축) |

에피소드당 평균 57 프레임. 전체 중 173판에서 파지와 배치가 모두 검출된다
(나머지 27판은 배치 직전에 저장을 종료했거나 그리퍼가 닫힌 채 끝났다).

---

## 2. 수집 환경

| 항목 | 사양 |
|---|---|
| 로봇 | Franka Research 3 + Franka Hand |
| 제어 | `joint_impedance_controller` (GELLO 텔레오퍼레이션) |
| 카메라 | Intel RealSense D405 × 2, 848×480 @ 30 fps |
| · third | 삼각대 고정, 부감 |
| · wrist | 그리퍼 측면 마운트 |
| 리더암 | 자체 제작 GELLO (U-Arm Config3 + Feetech STS3215 × 8) |

### 카메라 노출

자동 노출과 자동 화이트밸런스는 끄고 고정했다. 수집 세션마다
조명 조건이 달라 노출값 자체는 변하지만, **결과 밝기를 아래 값에 맞췄다.**

| | 전체 평균 | 채널 [R, G, B] |
|---|---|---|
| third | 163.0 | [147.3, 171.4, 170.3] |
| wrist | 133.4 | [126.4, 136.0, 137.9] |

256×256 리사이즈 후 측정한 에피소드 전체 평균이다. 특정 프레임(예: 파지
순간)은 볼이 화면을 가려 훨씬 어두우므로 단일 프레임을 기준으로 삼으면
안 된다.

---

## 3. 원본 형식

```
episodes_groot/ep_XXX/
├── rgb/00000.png      third view, 848×480
├── wrist/00000.png    wrist view, 848×480
└── meta.json
```

`meta.json` 구조:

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

**액션은 원본에 저장하지 않는다.** TCP 절대값만 남기고 변환 단계에서
만든다. 액션 표현을 바꿔도 재수집이 필요 없다.

`gello` 필드는 리더암 관절각으로, 학습에는 사용하지 않는다. 관절 공간
학습을 나중에 검토할 여지를 남겨둔 것이다.

---

## 4. LeRobot v3.0 변환 형식

`nvidia/gr00t17-lerobot-libero_spatial-640`과 동일한 피처 구성이다.

| 피처 | dtype | shape |
|---|---|---|
| `observation.images.image` | video | (256, 256, 3) |
| `observation.images.wrist_image` | video | (256, 256, 3) |
| `observation.state` | float32 | (8,) |
| `action` | float32 | (7,) |

```python
state[t]  = [x, y, z, aa1, aa2, aa3, grip_width, -grip_width]   # 현재
action[t] = [x, y, z, aa1, aa2, aa3, grip_width]_{t+1}          # 다음, 절대값
```

**액션은 절대 TCP 자세다.** GR00T가 내부에서 상대화하므로
(`relative = action - state`) 델타로 미리 만들면 이중 처리가 된다.

그리퍼는 ±1이 아니라 **실제 핑거 폭(m)** 을 쓴다. `state`와 단위를 맞춰
다른 차원과의 스케일 불균형을 피한다.

axis-angle의 ±π 불연속은 `ref_axis_angle` 기준으로 통일한다.

### 정규화 통계 (`norm_stats.json`)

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

`scale_trans` / `scale_rot`는 델타 표현을 쓰던 시기의 잔재로, 현재 절대
액션 형식에서는 액션 생성에 사용하지 않는다. 기록만 남긴다.

`ref_axis_angle`은 롤아웃 어댑터에서 실물 state의 회전 부호를 학습 데이터와
맞출 때 필요하다.

---

## 5. 통계

### 파지 시점 TCP (n = 200)

| 축 | mean | min | max | std |
|---|---|---|---|---|
| x | 0.6774 | 0.5463 | 0.7820 | 0.0574 |
| y | 0.0649 | -0.1112 | 0.2561 | 0.0696 |
| z | **0.0875** | **0.0618** | **0.1043** | **0.0073** |

**z 분산이 작다**(std 7.3 mm). 파지 고도는 볼 형상에 의해 결정되므로
거의 일정하다. 롤아웃의 `Z_FLOOR` 값은 이 분포에서 유도한다.

x·y는 물체 배치를 다양하게 한 결과로 넓게 퍼져 있다.

### 배치 시점 TCP (n = 173)

| 축 | mean | min | max | std |
|---|---|---|---|---|
| x | 0.6581 | 0.4820 | 0.8112 | 0.0970 |
| y | 0.0607 | -0.1212 | 0.2874 | 0.1014 |
| z | 0.1052 | 0.0688 | 0.1644 | 0.0116 |

### 파지 → 배치 변화 (모집단 평균)

```
x   -19.3 mm
y    -4.2 mm
z   +17.7 mm
```

> 개별 에피소드의 변화량은 이보다 훨씬 크다. 예를 들어 `ep_050`은
> x가 -176 mm였다. 접시 위치를 매 판 바꿨기 때문에 배치 시점 x의 표준편차가
> 97 mm에 달한다. **한 판의 값을 데이터셋 특성으로 일반화하면 안 된다.**

### 그리퍼

| 항목 | 값 |
|---|---|
| 열림 폭 | 0.0401 m |
| 파지 후 폭 | mean 0.0036, min 0.0027, max 0.0084 |
| CLOSE 프레임 비율 | 49.7 % |

파지 후 폭이 0.0036 m로 거의 완전히 닫힌다. 검은 그릇 벽이 얇아
핑거가 맞닿는 수준까지 들어간다. 롤아웃에서 `grip_width`가 0.01 이상이면
헛잡음으로 판정할 수 있다.

### 프레임 분포

| 항목 | 값 |
|---|---|
| z < 0.13 구간 | 65.2 % |
| 스텝당 TCP 이동 | mean 9–12 mm, p95 40–45 mm |
| 파지 전 정렬 대기 | 12–18 step (1.2–1.8 s) 정지 |

**정렬 대기 구간이 존재한다.** 조작자가 파지 위치에 도달한 뒤 확인하고
그리퍼를 닫았기 때문이다. 정책도 이 패턴을 학습하므로, 롤아웃에서
파지 위치 도달 후 곧바로 닫히지 않는 것은 정상이다.

---

## 6. 수집 절차

```
1 (기록 시작) → 접근 → 하강 → 정렬(12~18 step 대기) → 파지
→ 이송 → 배치 → 2 (저장)
→ (기록 밖) 리더암 시작자세 복귀 → 물체 재배치
```

복귀는 반드시 저장 이후에 한다. 기록 안에 넣으면 "물체를 놓고 원위치로
돌아가는" 동작까지 학습된다.

### 배치 다양성

검은 그릇 두 개(타깃 / 비타깃)를 쿠키박스 좌우로 번갈아 배치하고,
접시 위치도 매 판 바꿨다. 파지 시점 x·y의 표준편차(57 mm / 70 mm)가
그 결과다.

### 폐기 기준

볼을 놓쳤거나, 접시 밖에 떨어뜨렸거나, 가장자리를 밀면서 잡은 판은
`3` 키로 폐기했다. 부정확한 예시가 섞이면 정밀도가 오르지 않는다.

---

## 7. 학습 결과

| 데이터 | 스텝 | 재현 오차 \|xyz\| | x | y | z | 그리퍼 정확도 |
|---|---|---|---|---|---|---|
| 101 ep | 6000 | 62.3 mm | 44.5 | 24.5 | 17.4 | 81.7 % |
| **200 ep** | **12000** | **49.5 mm** | **35.3** | **17.4** | **16.7** | **95.0 %** |

학습 데이터 60 프레임에 대한 재현 오차. 데이터를 두 배로 늘려
**위치 오차 21 %, y 오차 29 % 감소**, 그리퍼 분류는 81.7 → 95.0 %.

**파지 구간의 역전이 가장 중요하다.**

| | 101 ep | 200 ep |
|---|---|---|
| 파지 구간 (z < 0.13) | 67–76 mm | **42.8–48.4 mm** |
| 접근 구간 (z ≥ 0.13) | 49–63 mm | 58.3–64.9 mm |

101판에서는 볼에 가까울수록 오차가 커졌는데, 200판에서는 반대로 작아진다.
정밀도가 필요한 구간에서 좋아진 것이며, 실물 파지 성공으로 이어졌다.

---

## 8. 재현

### 변환

```bash
cd ~/lerobot
uv run python to_lerobot_groot.py <원본경로> local/task6_franka_v5 --fps 10
```

### 학습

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

RTX PRO 6000 Blackwell 1장 기준 약 80분.

---

## 9. 샘플

`docs/samples/`에 `ep_014`의 주요 시점 프레임을 수록했다.
54 프레임, 파지 24 step, 배치 53 step, 파지 고도 0.084 m로
데이터셋 평균(0.0875)에 가까운 판이다.

### 전 과정

**1. 장면 구성 (step 0, third)**

검은 볼 두 개(스토브 위 / 책상 위), 쿠키박스, 접시, 작은 그릇.
타깃은 쿠키박스 옆 볼이다.

![장면 구성](samples/third_00000.png)

**2. 접근 (step 16, wrist)**

쿠키박스 옆 타깃 볼이 그리퍼 아래에 들어온다.
Task6의 공간 관계가 화면에 그대로 드러난다.

![접근](samples/wrist_00016.png)

**3. 파지 (step 24, wrist)**

![파지](samples/wrist_00024.png)

**4. 이송 (step 38, third)**

![이송](samples/third_00038.png)

**5. 배치 완료 (step 53, wrist)**

접시 안에 볼이 놓인 상태.

![배치 완료](samples/wrist_00053.png)

### 전체 목록

| step | third | wrist | 시점 |
|---|---|---|---|
| 0 | `third_00000.png` | `wrist_00000.png` | 시작 자세 |
| 16 | `third_00016.png` | `wrist_00016.png` | 하강 · 접근 |
| 24 | `third_00024.png` | `wrist_00024.png` | 파지 |
| 38 | `third_00038.png` | `wrist_00038.png` | 이송 |
| 53 | `third_00053.png` | `wrist_00053.png` | 배치 완료 |

### 뷰별 특성

**third 뷰**는 장면 전체 구성을 보여준다. 다만 로봇이 작업 중일 때
(`00024`, `00038`)는 팔이 책상 중앙을 가린다.

**wrist 뷰**는 태스크의 공간 관계를 직접 보여준다. `wrist_00016`과
`wrist_00024`에서 쿠키박스 옆 검은 볼이 그리퍼 바로 아래에 크게 잡힌다.

배치 완료는 `wrist_00053`이 명확하다. third 뷰에서는 카메라 각도 때문에
볼과 접시가 겹쳐 보여 판단이 어렵다.
