[English](README.md) | [한국어](README.ko.md)

# GR00T N1.7 × GELLO — Franka FR3 실물 Pick-and-Place

LIBERO-Spatial Task6를 Franka Research 3 실물에서 수행한다.
GELLO 텔레오퍼레이션으로 시연을 모으고, GR00T N1.7을 파인튜닝해
pick-and-place 전 구간을 실행한다.

```
Task6: pick up the black bowl next to the cookie box and place it on the plate
```

검은 그릇이 둘 있는 장면에서 **쿠키박스 옆 그릇**을 선택하는 공간 관계
그라운딩이 핵심이다. 접시는 목적지일 뿐 선택 기준이 아니다.

![장면 구성](docs/samples/third_00000.png)

---

## 결과

200 에피소드로 파인튜닝한 모델이 **S1–S9 전 구간을 완주**했다.
파인튜닝 전에는 S1(목표 선택)조차 통과하지 못했다.

| 단계 | Sub-task | Baseline | 101 ep | **200 ep** |
|---|---|:---:|:---:|:---:|
| S1 | 공간 지시 기반 목표 그릇 선택 | ✗ | ✓ | ✓ |
| S2 | 목표 그릇 접근 | ✗ | ✓ | ✓ |
| S3 | Pre-grasp 자세 정렬 | ✗ | △ | ✓ |
| S4 | 그리퍼 삽입 및 접촉 | ✗ | △ | ✓ |
| S5 | 그리퍼 폐쇄 및 안정 파지 | ✗ | △ | ✓ |
| S6 | 물체 들어 올리기 | ✗ | ✓ | ✓ |
| S7 | 지지면·장애물에서 안전하게 이탈 | ✗ | ✓ | ✓ |
| S8 | 접시까지 안정적으로 이송 | ✗ | ✓ | ✓ |
| S9 | 접시 위 정렬 및 하강 | ✗ | ✗ | **✓** |

### 데이터 보강 효과

학습 데이터 60 프레임에 대한 재현 오차.

| | 101 ep | **200 ep** | 개선 |
|---|---|---|---|
| \|xyz\| mean | 62.3 mm | **49.5 mm** | -21 % |
| x | 44.5 | **35.3** | -21 % |
| y | 24.5 | **17.4** | -29 % |
| 그리퍼 분류 정확도 | 81.7 % | **95.0 %** | |

**파지 구간(z < 0.13)의 역전이 결정적이었다.** 101판에서는 볼에 가까울수록
오차가 커졌으나(67–76 mm) 200판에서는 반대로 작아진다(43–48 mm).

파라미터 조정(체크포인트, denoising, GAIN, 임계값 등)으로는 개선되지 않았고,
**데이터 보강만이 효과가 있었다.**

---

## 태스크 수행 과정

**접근** — 쿠키박스 옆 타깃 볼이 손목 카메라에 들어온다

![접근](docs/samples/wrist_00016.png)

**파지**

![파지](docs/samples/wrist_00024.png)

**배치 완료**

![배치](docs/samples/wrist_00053.png)

---

## 구성

```
GELLO 텔레오퍼레이션 ─┐
gello_collect_groot.py ├─ 로봇 PC (TITAN RTX)
groot_rollout.py      ─┘
        │  sshfs 공유 파일 IPC
        ▼
groot_action_writer.py ─┐
lerobot_train          ─┴─ 서버 (RTX PRO 6000 Blackwell)
```

| 항목 | 사양 |
|---|---|
| 로봇 | Franka Research 3 + Franka Hand |
| 카메라 | Intel RealSense D405 × 2 (부감 / 손목) |
| 리더암 | 자체 제작 GELLO (U-Arm Config3 + Feetech STS3215 × 8) |
| ROS 2 | Jazzy (`ROS_DOMAIN_ID=42`) |
| 정책 | GR00T N1.7 (3B), LeRobot 0.6.2 |
| 출발 체크포인트 | `nvidia/gr00t17-lerobot-libero_spatial-640` |

**추론은 서버에서 한다.** TITAN RTX는 bf16 하드웨어 지원이 없어 같은 모델이
27배 느리다(3536 ms vs 130 ms). 추론 지연은 정렬 안정성에 직결되며,
3.5 s → 1.1 s로 줄이자 파지 위치 흔들림이 35 mm → 14 mm가 됐다.

---

## 빠른 시작

### 수집

```bash
./scripts/start_cameras.sh
./scripts/set_camera.sh
python3 scripts/check_bright.py        # 학습 데이터 밝기와 대조

# GELLO 스택 기동 후
python3 scripts/gello_collect_groot.py # 1 시작 / 2 저장 / 3 폐기
```

### 변환 · 학습

```bash
uv run python scripts/to_lerobot_groot.py <원본경로> local/task6_franka_v5 --fps 10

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

### 롤아웃

```bash
# 서버 — 정책
CKPT=outputs/task6_v7/checkpoints/012000/pretrained_model \
STATS_REPO=local/task6_franka_v5 DENOISE=4 \
uv run python scripts/groot_action_writer.py

# 로봇 PC — 실행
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

## 핵심 기술 사항

재현하려면 아래 네 가지가 모두 맞아야 한다. 하나만 틀려도 파지가 되지 않는다.
상세 근거는 [`docs/TECHNICAL_GUIDE.ko.md`](docs/TECHNICAL_GUIDE.ko.md) 참조.

**액션은 절대 TCP 자세로 저장한다.** GR00T가 내부에서 상대화하므로
(`relative = action - state`) 델타를 미리 만들면 이중 처리가 되어 청크 간
일관성이 무너진다(경계 코사인 -0.98).

```bash
--policy.use_relative_actions=true
--policy.relative_exclude_joints='["gripper"]'
```

**그리퍼는 ±1이 아니라 실제 폭(m)을 쓴다.** `state`와 단위를 맞추지 않으면
스케일이 100배 차이 나 CLOSE를 학습하지 못한다.

**추론 전처리를 학습과 일치시킨다.** `dataset_meta` 전달과
`return_uint8=True`가 빠지면 재현 오차가 5배 커진다(0.032 → 0.17 m).

**실물 그리퍼는 명령 후 1.4초 뒤에 닫힌다.** 그 사이 정책이 다음 동작을
시작해 파지 전에 들어올린다. CLOSE 후 로봇을 정지시켜야 한다(`GRIP_SETTLE`).

---

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/TECHNICAL_GUIDE.ko.md`](docs/TECHNICAL_GUIDE.ko.md) | 액션 표현, 하네스 설계, 디버깅 결정 트리, 배제된 가설 |
| [`docs/DATASET.md`](docs/DATASET.md) | 데이터셋 명세, 통계, 샘플 프레임 |

## 파일

```
scripts/
├── gello_collect_groot.py    GELLO 수집 (관측만 기록)
├── to_lerobot_groot.py       LeRobot v3.0 변환
├── groot_action_writer.py    정책 서버 (서버에서 실행)
├── groot_rollout.py          ROS2 롤아웃 어댑터
├── check_action_format.py    학습 데이터 재현 검증
├── diag_offline.py           오프라인 정밀도 진단 (서버)
├── check_bright.py           카메라 밝기 비교
├── start_cameras.sh          카메라 기동 (도메인 42)
├── set_camera.sh             노출 고정
└── to_rollout.sh             velocity 컨트롤러 전환
```

---

## 남은 과제

**성공률 측정.** 전 구간 성공은 확인했으나 N회 반복 성공률이 없다.

**접근 중 진동.** `Z_SLOW` 경계에서 명령이 튄다.

**Temporal ensemble.** 여러 청크의 같은 시점 예측을 평균해 변동을 줄인다.
어댑터 수정만으로 가능하다.

**Position 제어 전환.** x 오차가 y의 두 배(35 vs 17 mm)인 것과 연결될 수 있다.
