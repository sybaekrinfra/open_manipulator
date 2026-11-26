# Monami 153: 손목 카메라로 펜 집어 올리기

목표는 **접근 → 집기 → 펜 전체를 3 cm 이상 들어 0.5초 유지**까지입니다.
옮겨 놓기나 내려놓기는 포함하지 않습니다. 기존 ROS Teleoperation으로 사람이 성공 시연을
모으고, 손목 RGB와 관절 상태에서 다음 관절 목표를 예측하는 영상 모방학습을 수행합니다.

학습·정책 실행은 현재 **Isaac Sim 안의 OMX와 손목 카메라**를 대상으로 합니다.
실제 OMX에 자율제어 명령을 보내는 코드는 포함하지 않습니다.
환경은 `~/isaacsim` + `~/IsaacLab`이며 uv나 별도 가상환경은 사용하지 않습니다.

**초기 손목 영상에서 전체 동작을 예측하는 최신 모델의 실행·재학습은
[PEN_LIFT_2.md 14번](PEN_LIFT_2.md#14-초기-영상에서-전체-동작-예측)을 참고하세요.**
고정 초기 자세와 좁은 펜 위치 범위에서 검증하는 방식입니다.

## 펜 자산과 장면

저장소 루트의 [monami_153.usda](../monami_153.usda)를 그대로 참조합니다.
확인한 실제 메시 범위는 약 `142 × 8 × 9.24 mm`, 질량은 `5 g`입니다.
길이 방향은 로컬 X축이며, 파일에는 볼펜 끝을 넣은 상태로 기재되어 있습니다.
질량·관성·마찰 설정과 convex hull 충돌체 4개가 들어 있습니다.
시뮬레이션에서 원본 파일을 수정하거나 펜을 그리퍼에 강제로 고정하지 않습니다.

펜은 기본적으로 `(0.24, 0, 0.006) m`에서 작업면 위로 낙하·안착합니다.
로봇 초기 자세는 카메라가 작업면을 향하도록 바꾸며, 카메라 장착 위치와 각도는 유지합니다.
녹화 GUI는 아래 4분할 화면에서 실제 손목 카메라 시점을 자동으로 표시합니다.
8 mm 펜에 맞춘 기본 `robust` 접촉 설정은 contact offset `1 mm`, rest offset `0`,
펜·로봇 링크의 Speculative CCD, 솔버 반복 32/8회입니다. 펜의 Convex Hull 4개는 유지합니다.
이 설정은 관통을 줄이기 위한 보강이며, 실제 그리퍼 조작에서 관통 해결을 보장하지는 않습니다.
`--contact_profile legacy`는 이전 접촉 설정(0.5 mm, CCD 보강 없음)을 사용합니다.
기존 데이터셋의 리플레이와 체크포인트 실행은 기록 당시 접촉 설정을 복원합니다.

새 수집의 기본 구동은 `--gripper_profile precision`입니다. 팔 stiffness/damping은 `40/1.0`,
손목은 `20/0.5`, 그리퍼는 `2.0/0.08`이며 그리퍼 토크·속도는 `0.08 N·m / 0.8 rad/s`로
제한합니다. 손가락은 Convex Decomposition 충돌체와 PhysX mimic 결합을 사용합니다.
조정 이유, 새 자동 시연·재학습 명령과 검증 결과는
[PEN_LIFT_2.md 12번](PEN_LIFT_2.md#12-구동충돌-설정-조정-후-다시-수집하기)을 참고하세요.
과거 데이터·모델에 구동 설정이 없으면 종전 `legacy`를 복원합니다.

## 1. Teleoperation 명령 연결

[LAUNCH.md](../LAUNCH.md)의 Cyclone DDS / 도메인 39 환경에서 `omx_ai.launch.py`를 실행합니다.
이 launch는 실제 Follower도 움직인다는 점은 기존과 같습니다.
새 **호스트 터미널**에서 다음 명령을 실행합니다.

```bash
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./isaaclab/run.sh relay
```

`trajectory_to_isaac.py` 없이 `/leader/joint_trajectory`를 직접 사용합니다.

## 2. 펜 시연 수집

다른 **호스트 터미널**에서 실행합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh record --task pen_lift --auto_save_success --viz kit \
  --dataset isaaclab/datasets/pen_001.hdf5
```

`--viz kit` 녹화 화면은 기본적으로 **4분할**입니다 (`--layout quad`).

| 왼쪽 | 오른쪽 |
| --- | --- |
| Top: 위에서 본 작업면 | Front: 로봇 정면(+X에서 바라봄) |
| Overview: 로봇과 작업면 전체 | Robot Camera: 로봇에 달린 손목 카메라 |

Stage, Layer, Render Settings, Property, Content Browser, Console 등의 편집 패널은
이 실행에서 숨깁니다. 원본 USD나 사용자 기본 레이아웃 파일은 수정하지 않습니다.
위·정면·전체 시점은 관찰용 고정 카메라이며, 오른쪽 아래는 로봇을 따라 움직이는
기존 `Robot_Camera`입니다. 각 화면의 표시 해상도는 `640×480`이고,
데이터셋의 손목 RGB 해상도는 아래 설정을 그대로 사용합니다.
네 시점 렌더링으로 GPU 부하는 늘어날 수 있습니다.
기본 편집 화면이 필요하면 녹화 명령에 `--layout default`를 추가합니다.
`--viz none` 등 GUI 없는 실행에는 이 레이아웃을 적용하지 않습니다.

펜 작업에서는 손목 RGB 녹화를 자동으로 활성화합니다. 기본 영상은 `320×240`,
제어/저장은 `30 Hz`, 펜 작업 물리는 기본 `480 Hz`입니다 (`--physics_hz`로 변경 가능).

1. `reset` 후 시뮬레이션의 초기 자세에 가깝게 Leader를 맞춥니다.
2. **수집 터미널**에 `r` + Enter를 입력하고, 초기 자세에서 펜으로 접근하는 과정부터 녹화합니다.
   펜 바로 앞까지 이동한 뒤 녹화를 시작하면 정책은 초기 자세에서 접근하는 동작을 배우지 못합니다.
3. 펜에 접근하고, 양쪽 손가락으로 잡은 뒤 천천히 들어 올립니다.
4. 성공 기준이 충족되면 에피소드를 성공으로 자동 저장하고 녹화를 멈춥니다.
5. `reset` + Enter로 로봇과 펜을 초기화합니다. 다시 Leader 준비 자세를 맞추고 `r`로 시작합니다.

`reset`마다 펜의 XY 위치는 기준점 주변 ±2 cm, yaw는 ±0.3 rad에서 바뀝니다.
처음 조작을 익힐 때는 위치와 방향을 고정해도 됩니다.

```bash
./isaaclab/run.sh record --task pen_lift --auto_save_success --viz kit \
  --position_jitter 0 --yaw_jitter 0 \
  --dataset isaaclab/datasets/pen_fixed_001.hdf5
```

`--pen_x`, `--pen_y`는 m, `--pen_yaw`는 rad 단위입니다.
학습 데이터에는 이후 여러 위치·방향에서 얻은 성공 시연을 포함하세요.
카메라 시야 밖까지 탐색하는 동작은 해당 탐색 시연을 별도로 수집해야 합니다.

| 터미널 입력 | 동작 |
|---|---|
| `r` | 녹화 시작 |
| `s` | 검증된 리프트를 성공으로 수동 저장 |
| `f` | 실패 시연 저장 |
| `u` | 성공 여부 미지정 저장 |
| `d` | 현재 시연 버리기 |
| `reset` | 저장/버리기 후 초기화 및 펜 위치 재배치 |
| `q` | 종료 |

성공은 펜 중심이 아니라 **회전까지 고려한 펜 전체 bounding box의 최저점**을 기준으로 합니다.
작업면에서 3 cm 이상, 양쪽 손가락과 펜 사이 접촉력이 각각 `0.002 N` 초과,
수직 속도 절댓값 `0.15 m/s` 미만인 상태가 0.5초 유지되어야 합니다.
이는 접촉을 동반한 리프트 판정이며, 공중으로 튕겨 올라간 펜은 성공으로 처리하지 않습니다.
접촉 센서가 없는 상태를 성공으로 대체하지 않습니다.

터미널에 펜의 최저점 높이와 양쪽 접촉력이 표시됩니다.
검증되지 않은 상태에서 `s`를 입력하면 성공 저장을 거부합니다.
이 기준값은 `--lift_height`, `--hold_seconds`로 바꿀 수 있습니다.

## 3. 확인 및 리플레이

```bash
./isaaclab/run.sh inspect --dataset isaaclab/datasets/pen_001.hdf5

# 로봇과 펜의 저장 상태를 그대로 재생
./isaaclab/run.sh replay --dataset isaaclab/datasets/pen_001.hdf5 --viz kit

# 저장한 관절 목표로 물리를 다시 실행
./isaaclab/run.sh replay --dataset isaaclab/datasets/pen_001.hdf5 --mode actions --viz kit
```

펜 pose·속도, 손목 RGB, 관절 상태·목표, 접촉력·최저점 높이·성공 여부가 기록됩니다.
`obs/pen_pose`와 `task/*`는 점검과 성공 판정용입니다. **정책 입력으로 사용하지 않습니다.**
접촉 물리를 다시 실행하는 `actions` 모드는 저장 상태 재생과 차이가 생길 수 있습니다.

## 4. 영상 모방학습

```bash
./isaaclab/run.sh train --dataset isaaclab/datasets/pen_001.hdf5 \
  --epochs 50 --batch_size 64
```

여러 수집 파일을 한 번에 사용할 수 있습니다.

```bash
./isaaclab/run.sh train --dataset \
  isaaclab/datasets/pen_001.hdf5 isaaclab/datasets/pen_002.hdf5 \
  --epochs 50 --output isaaclab/checkpoints/pen_bc_001
```

기본 학습은 다음 조건을 만족하는 에피소드만 선택합니다.

- 실제 ROS 입력(`input_source=udp`)으로 수집한 펜 작업
- 손목 RGB 영상 포함
- 에피소드 성공 라벨과 기록된 리프트 성공 판정이 모두 참
- 시작 시 펜이 이미 성공 높이 이상 떠 있는 시연은 제외

학습 시연은 최초 리프트 성공 시점에서 자릅니다.
검증은 프레임을 섞지 않고 **에피소드 단위로 분리**하므로 최소 성공 시연 2개가 필요합니다.
2개는 실행을 위한 최소 조건이며, 그 개수만으로 새로운 위치에서 성공한다고 볼 수는 없습니다.
실패·미지정 시연은 기본 학습에서 제외합니다.
`r` 입력 시 이미 펜을 들고 있다면 녹화를 시작하지 않습니다. 매 시연 전에 `reset`하세요.
물리 주파수 또는 접촉 프로파일이 다른 파일은 한 학습에 섞지 않습니다.
학습 시 `[BC] WARNING: nearest demonstration start differs ...`가 나오면
정책의 기본 초기 자세와 시연 시작 자세가 맞지 않는다는 뜻입니다.
처음부터 접근하는 시연을 추가해야 하며, epoch만 늘려서는 이 차이가 해소되지 않습니다.

모델 입력과 출력은 다음과 같습니다.

```text
손목 RGB 최근 3프레임 + 현재 관절각 7개 + 관절속도 7개
  → CNN + MLP
  → 다음 6개 관절 목표의 현재 관절각 대비 변화량
```

이미지와 관절 상태를 직접 사용하는 Behavior Cloning 기준 모델입니다.
별도 물체 탐지기의 정답 위치나 시뮬레이션 펜 좌표를 전달하지 않습니다.
사전학습 모델 다운로드 없이 이 컴퓨터의 GPU에서 학습합니다.

출력 폴더에는 `best.pt`, `last.pt`, `config.json`, `metrics.jsonl`이 생성됩니다.
검증 손실이 가장 낮은 모델을 `best.pt`로 저장합니다.
손실 감소만으로 집기 성공을 판단하지 말고 다음 단계에서 실제 rollout을 평가합니다.

## 5. 시작 조건을 맞춰 단계별로 평가

ROS 중계와 실제 Leader 없이, Isaac Sim에서 실행합니다. 먼저 학습에 사용한 시연의
초기 로봇 자세와 펜 pose(위치·방향)를 복원하고, 펜을 고정한 조건에서 정책을 평가합니다.
매 제어 단계에서는 모델이 손목 RGB·관절 상태만 보고 명령을 예측합니다.
시연의 정답 동작이나 이후 상태는 정책에 전달하지 않습니다.

### 5-1. 시연 시작 자세 + 고정 펜

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_retrain_20261126_300/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_001.hdf5 \
  --demo_episode demo_0 --episodes 1 --episode_seconds 15 --viz kit
```

`--demo_dataset`은 이 체크포인트에 사용한 원본 수집 파일입니다.
`--demo_episode`는 시작 상태를 가져올 에피소드입니다. 다른 시연도 `demo_1` 등으로 바꿔
확인할 수 있습니다. 데이터셋을 덮어쓰지 말고 원본을 보관하세요.
관절 순서, USD 지문, 물리 주파수와 접촉 프로파일이 모델과 다르면 실행을 거부합니다.
이 평가는 **시연 시작 조건에서의 집기 검사**이며, 기본 자세에서 접근하는 능력이나
새 펜 위치에 대한 일반화 성능을 의미하지 않습니다.

같은 초기 조건에서 원본 시연 명령이 물리적으로 재현되는지 확인하려면 위 명령에
`--action_source recorded`를 추가합니다. 이 경우 출력은 `REPLAY CHECK`이며,
저장한 명령을 재생하므로 **학습 모델의 성공으로 집계하면 안 됩니다.**

### 5-2. 같은 로봇 시작 자세 + 펜 위치 변화

5-1에서 모델의 집기가 확인된 뒤 실행합니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_retrain_20261126_300/best.pt \
  --reset_mode demo --demo_dataset isaaclab/datasets/pen_001.hdf5 \
  --demo_episode demo_0 --randomize_demo_pen \
  --episodes 10 --episode_seconds 15 --seed 100 --viz kit
```

로봇은 시연 자세로 복원하고, 펜은 학습 메타데이터의 기준 XY/yaw와 jitter 범위에서
재배치한 뒤 안착시킵니다. 새로운 위치에서 실패하면 해당 위치·방향의 성공 시연을
추가하고 다시 평가합니다.

### 5-3. 기본 초기 자세에서 접근부터 수행

기본 초기 자세부터 접근하는 시연을 학습한 뒤 실행합니다.

```bash
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_retrain_20261126_300/best.pt \
  --reset_mode home --episodes 10 --episode_seconds 15 --seed 100 --viz kit
```

이 단계는 기본 초기 자세에서 손목 카메라로 접근·집기·리프트까지 수행하는 검사입니다.
결과 리포트에는 `reset_mode`, `fixed_demo_pen`, `action_source`, 초기 관절각·펜 pose,
양쪽 최대 접촉력, 리프트 높이·접촉 유지 시간이 기록됩니다.
관절·속도 제한을 적용하며, 펜의 정답 pose는 초기 배치 및 성공 평가에만 사용합니다.
데이터와 모델·리포트는 Git에서 제외됩니다.

### 같은 시작 조건에서 직접 확인한 결과 (2026-11-26)

현재 체크포인트 `pen_bc_20261126T010843_819409/best.pt`와 `pen_001.hdf5:demo_0`을 사용했습니다.

| 실행 | 결과 | 관측 |
| --- | --- | --- |
| 학습 모델, 시연 초기 상태 고정, 15초 1회 | 성공 0/1회 | 펜 리프트 없음, 오른쪽 손가락 접촉 없음 |
| 원본 명령 재생, 동일 초기 상태, 1회 | 성공 1/1회 | 최저점 약 12.5 cm, 양쪽 접촉으로 0.5초 유지 |

따라서 시작 상태를 맞추는 것만으로 현재 모델의 실패가 해결되지는 않았습니다.
이번 조건에서는 원본 동작이 물리적으로 재현되지만, 모델은 그 동작을 충분히 재현하지
못했습니다. 이 한 번의 비교로 다른 시작 조건의 물리 관통 문제까지 해결됐다고 판단하면 안 됩니다.
모델 성공률을 검증한 상태는 아니며, 5-1에서 먼저 모델 성공을 확인해야 합니다.
리포트: `isaaclab/reports/pen_demo_start_20261126.json`,
`isaaclab/reports/pen_demo_reference_20261126.json`.

## 자동 점검과 실제 학습의 구분

```bash
./isaaclab/run.sh test

# ROS 없이 수집 파이프라인 확인: 이 시연은 성공 학습 데이터가 아닙니다.
./isaaclab/run.sh record --task pen_lift --input_source sine --auto_start \
  --max_steps 30 --dataset /tmp/pen_pipeline_test.hdf5 --viz none

# 학습 코드가 도는지만 확인하는 명시적 테스트 옵션
./isaaclab/run.sh train --dataset /tmp/pen_pipeline_test.hdf5 \
  --allow_test_data --validation_fraction 0 --epochs 2 \
  --output /tmp/pen_pipeline_checkpoint
```

시험용 입력으로 만든 체크포인트에는 `test_only=true`를 기록합니다.
일반 정책 실행은 이를 거부하며, 코드 연결 점검에만 `--allow_test_checkpoint`를 사용할 수 있습니다.
시험용 사인파 데이터로는 펜 잡는 동작을 배울 수 없습니다.

## 실물로 옮기는 단계

현재 단계는 시뮬레이션의 손목 카메라로 펜 리프트를 학습·평가하는 과정입니다.
실제 손목 카메라를 쓰려면 RGB 해상도·렌즈·장착 자세와 관절 영점·방향을 맞추고,
실물 시연 또는 시각 차이를 반영한 데이터로 보정해야 합니다.
시뮬레이션 성공률과 실제 로봇 성공률은 별도로 측정해야 합니다.

## 학습 결과 점검 (2026-11-26)

기존 `pen_bc_20261126T005105_586871` 체크포인트는 `pen_001.hdf5`만 사용했습니다.
학습은 `demo_0` 156프레임, 검증은 이미 펜을 든 상태로 시작한 `demo_1` 15프레임이었습니다.
기본 초기 자세에서 15초간 1회 평가한 결과 성공 0/1회였으며, 접촉 유지도 없었습니다.
한 번의 평가는 전체 성공률 추정이 아니라 해당 실패를 재현한 결과입니다.
이후 수집한 `pen_480_001.hdf5`의 6개 시연은 기존 모델에 자동 반영되지 않습니다.
새 데이터를 사용하려면 해당 파일을 명시해 다시 학습해야 합니다.

```bash
./isaaclab/run.sh train --dataset isaaclab/datasets/pen_480_001.hdf5 \
  --epochs 50 --output isaaclab/checkpoints/pen_480_next
```

시연이 기본 초기 자세부터 접근을 포함하는지 먼저 리플레이로 확인하세요.
검증 손실은 기록된 관절 목표 예측 오차입니다. 손실이 작아도 초기 자세에서
스스로 접근·집기·리프트에 성공한 것으로 해석하면 안 됩니다.

이번 점검에서 480 Hz 파일 6개로도 새 모델 `pen_480_audit_20261126`을 학습했습니다
(학습 5개 / 검증 1개, 50 epochs). 기본 초기 자세에서 15초 1회 평가 결과 역시 0/1회입니다.
가장 가까운 학습 시연 시작 자세도 기본 초기 자세와 최대 관절 차이 `0.835 rad`가 있었습니다.
이는 시작 조건 불일치를 보여주며, 실패의 유일한 원인이라고 확정한 것은 아닙니다.
평가 결과: `isaaclab/reports/pen_480_audit_20261126.json`.
현재 시연만으로 자율 집기 성공을 검증하지 못했습니다.

## 데이터셋 재학습 및 테스트 결과 (2026-11-26)

`pen_001.hdf5`의 성공 시연 4개로 300 epochs를 다시 학습했습니다.
학습 3개(175프레임), 검증 1개(65프레임), batch size 32를 사용했습니다.
기존 데이터셋과 체크포인트는 보존했습니다.

```bash
./isaaclab/run.sh train --dataset isaaclab/datasets/pen_001.hdf5 \
  --epochs 300 --batch_size 32 \
  --output isaaclab/checkpoints/pen_retrain_next
```

생성한 모델은 `isaaclab/checkpoints/pen_retrain_20261126_300/`에 있습니다.
검증 손실이 가장 작은 `best.pt`는 45 epoch 모델이며, `last.pt`는 300 epoch 모델입니다.

| 평가 모델 | 고정 시작 상태 | 15초 실행 결과 |
| --- | --- | --- |
| best.pt | 학습 시연 demo_0 | 집기 실패, 접촉 없음 |
| best.pt | 검증 시연 demo_2 | 집기 실패, 접촉 없음 |
| last.pt | 학습 시연 demo_0 | 집기 실패, 접촉 없음 |

따라서 위 5번 명령의 최신 모델도 실패 재현·점검용이며, 성공한 정책은 아닙니다.
학습 손실은 줄었지만 검증 손실이 증가하는 과적합이 관찰됐고,
현재 CNN+MLP 정책은 반복 학습만으로 폐루프 집기를 재현하지 못했습니다.
요약과 설정·개별 평가 결과는 `isaaclab/reports/pen_retrain_300_summary.md` 및
`pen_retrain_300_summary.json`에 저장했습니다.
