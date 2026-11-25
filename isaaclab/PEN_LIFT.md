# Monami 153: 손목 카메라로 펜 집어 올리기

목표는 **접근 → 집기 → 펜 전체를 3 cm 이상 들어 0.5초 유지**까지입니다.
옮겨 놓기나 내려놓기는 포함하지 않습니다. 기존 ROS Teleoperation으로 사람이 성공 시연을
모으고, 손목 RGB와 관절 상태에서 다음 관절 목표를 예측하는 영상 모방학습을 수행합니다.

학습·정책 실행은 현재 **Isaac Sim 안의 OMX와 손목 카메라**를 대상으로 합니다.
실제 OMX에 자율제어 명령을 보내는 코드는 포함하지 않습니다.
환경은 `~/isaacsim` + `~/IsaacLab`이며 uv나 별도 가상환경은 사용하지 않습니다.

## 펜 자산과 장면

저장소 루트의 [monami_153.usda](../monami_153.usda)를 그대로 참조합니다.
확인한 실제 메시 범위는 약 `142 × 8 × 9.24 mm`, 질량은 `5 g`입니다.
길이 방향은 로컬 X축이며, 파일에는 볼펜 끝을 넣은 상태로 기재되어 있습니다.
질량·관성·마찰 설정과 convex hull 충돌체 4개가 들어 있습니다.
시뮬레이션에서 원본 파일을 수정하거나 펜을 그리퍼에 강제로 고정하지 않습니다.

펜은 기본적으로 `(0.24, 0, 0.006) m`에서 작업면 위로 낙하·안착합니다.
로봇 초기 자세는 카메라가 작업면을 향하도록 바꾸며, 카메라 장착 위치와 각도는 유지합니다.
GUI에서 손목 시점을 보려면 카메라 선택 메뉴에서
`/World/envs/env_0/Robot/Geometry/world/link0/link1/link2/link3/link4/link5/Robot_Camera`를 선택합니다.
8 mm 펜에 비해 충돌 여유가 과도해지지 않도록, 이 장면의 로봇·펜 충돌체는
contact offset `0.5 mm`, rest offset `0`으로 설정합니다.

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

펜 작업에서는 손목 RGB 녹화를 자동으로 활성화합니다. 기본 영상은 `320×240`,
제어/저장은 `30 Hz`, 물리는 `120 Hz`입니다.

1. Leader를 조작해 카메라에서 펜이 보이고 그리퍼가 열린 준비 자세로 맞춥니다.
2. **수집 터미널**에 `r` + Enter를 입력합니다.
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

학습 시연은 최초 리프트 성공 시점에서 자릅니다.
검증은 프레임을 섞지 않고 **에피소드 단위로 분리**하므로 최소 성공 시연 2개가 필요합니다.
2개는 실행을 위한 최소 조건이며, 그 개수만으로 새로운 위치에서 성공한다고 볼 수는 없습니다.
실패·미지정 시연은 기본 학습에서 제외합니다.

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

## 5. 손목 카메라 정책으로 리프트 평가

ROS 중계와 실제 Leader 없이, Isaac Sim에서 모델을 실행합니다.

```bash
./isaaclab/run.sh policy --checkpoint isaaclab/checkpoints/pen_bc_001/best.pt \
  --episodes 10 --episode_seconds 15 --seed 100 --viz kit
```

매 시도마다 펜 위치와 방향을 바꾸고, 손목 RGB와 관절 상태를 읽어 폐루프로 제어합니다.
관절·속도 제한을 적용하며, 리프트 성공이 확인되면 해당 시도를 끝냅니다.
펜의 정답 pose는 성공 평가에만 사용합니다.
성공률, 시도별 높이·접촉 유지 시간과 초기 펜 pose는 `isaaclab/reports/`에 저장됩니다.
데이터와 모델·리포트는 Git에서 제외됩니다.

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
