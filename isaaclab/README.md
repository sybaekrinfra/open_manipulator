# OMX Isaac Lab 시연 수집 및 리플레이

**Monami 153 펜 리프트의 실제 Leader TeleOp 수집·리플레이·모방학습·정책 평가는
[PEN_LIFT_IL.md](PEN_LIFT_IL.md)를 참고하세요.** 기존 학습 결과와 전체 동작 예측 모델의 학습 명령도 포함합니다. 아래는 기본 큐브 장면의 사용법입니다.

BC 결과에 실행 중 관절 보정을 더하는 PPO 학습·평가와 흔들림·미끄러짐 조건 시험은 [PEN_LIFT_RL.md](PEN_LIFT_RL.md)를 참고하세요.

룰 기반 가상 시연으로 다시 학습하는 절차는 [IL_Virtual.md](IL_Virtual.md), 손목 USB 카메라와 실제 Follower를 연결하는 캡처·추론·실행 절차는 [PEN_LIFT_Deploy.md](PEN_LIFT_Deploy.md)에 있습니다.
배포 시 `./isaaclab/run.sh deploy ... --align_start --execute`를 사용하면 학습 시작 자세 정렬 → 안정화 → 새 손목 영상 캡처 → 추론 → 정책 실행을 순서대로 수행합니다. `--execute`를 빼면 정렬 미리보기만 수행합니다.
`--viz kit`은 실측 관절과 실제 USB 영상을 Isaac 4분할로, `--viz rviz`는 RViz로, `--viz both`는 두 화면으로 표시합니다. 배포가 끝나거나 중단되면 해당 배포의 화면과 카메라도 자동 종료됩니다. 성공 후 화면을 유지하려면 `--keep_viewer`를 추가하세요. 화면만 켜려면 `./isaaclab/run.sh deploy-view --kit`을 사용합니다. 카메라는 ROS 영상 토픽을 통해 추론과 공유합니다.
실물 경로는 기본 `--timing smooth_start`로 첫 목표까지의 이동을 분리해 전체 동작이 불필요하게 느려지는 것을 줄입니다. 속도 비교와 `--speed`·`--gripper_speed` 설정은 배포 가이드의 속도 개선 절을 참고하세요.

실물 시연과 SmolVLA로 전환하는 설계·준비 상태는 [PEN_LIFT_VLA.md](PEN_LIFT_VLA.md)에 정리했습니다. VLA 설치·학습·실물 집기 검증을 완료한 상태는 아닙니다.

이 컴퓨터의 `~/isaacsim` (6.0.1) 내장 Python과 `~/IsaacLab` (3.0)을 사용합니다.
uv, conda, 별도 가상환경이나 추가 패키지 설치는 필요하지 않습니다.
명령은 **호스트**의 `~/open_manipulator`에서 실행합니다.

실제 Leader의 관절 명령으로 시뮬레이션 OMX를 움직이고, 관절 상태·큐브 상태·선택적 손목
RGB 영상을 HDF5 에피소드로 저장합니다. 기본 장면에는 평평한 작업면과 20 g 큐브가 있습니다.
성공 여부는 사람이 표시하며 자동 성공 판정이나 학습 실행은 포함하지 않습니다.

## 1. 기존 Teleoperation 실행

[LAUNCH.md](../LAUNCH.md)의 절차로 Cyclone DDS / 도메인 39 환경에서 다음 launch를 실행해 둡니다.

```bash
# 컨테이너 안에서 실행
ros2 launch open_manipulator_bringup omx_ai.launch.py
```

이 launch는 실제 Follower도 제어합니다. 실제 Leader 명령은
`/leader/joint_trajectory`로 나옵니다.

## 2. ROS 명령 중계 — 새 호스트 터미널

```bash
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./isaaclab/run.sh relay
```

기본값은 `ROS_DOMAIN_ID=39`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`입니다.
이미 지정된 환경 변수는 유지하므로 이전 Zenoh 설정이 남아 있다면 위처럼 명시적으로 변경합니다.
ROS는 호스트의 `/opt/ros/jazzy`와 `/usr/bin/python3`를 사용합니다.
호스트에도 `ros-jazzy-rmw-cyclonedds-cpp` 패키지가 필요하며, 별도 Zenoh 데몬은 필요하지 않습니다.
같은 호스트의 Isaac 프로세스로 명령을 전달하므로 Isaac Sim 내부의 ROS/RMW 설정은 필요 없습니다.

```text
실제 Leader → /leader/joint_trajectory → ROS relay → localhost UDP → Isaac Lab
```

이 경로에서는 `trajectory_to_isaac.py`를 추가로 실행할 필요가 없습니다.
기존 변환 스크립트를 사용하고 싶다면 중계 명령만 다음으로 바꾸면 됩니다.

```bash
./isaaclab/run.sh relay --topic /isaac/joint_command --message_type joint_state
```

두 중계 명령 중 **하나만** 실행합니다. 기본 UDP 포트는 `15339`이며
동일 PC에서 실행하는 용도입니다. 포트를 바꾸면 relay와 record 모두 `--port`를 맞춥니다.

## 3. 시연 수집 — 또 다른 호스트 터미널

```bash
cd ~/open_manipulator
./isaaclab/run.sh record --viz kit --rgb
```

Isaac Sim 창이 열리며 Play는 자동으로 시작됩니다. 중계가 연결되면 Leader를 따라 움직입니다.
기존 GUI에서 열어 둔 OMX 장면 대신 **이 명령이 생성하는 장면**을 사용합니다.
원래 USD의 ROS OmniGraph는 로드하지 않아 제어 입력이 중복되지 않습니다.

녹화 GUI는 위·정면·전체 장면·로봇 손목 카메라의 **4분할 화면**을 기본으로 사용합니다.
Stage, Layer, Render Settings, Property, Content Browser, Console 등은 숨깁니다.
배치는 왼쪽 위 Top / 오른쪽 위 Front / 왼쪽 아래 Overview / 오른쪽 아래 Robot Camera입니다.
화면 표시는 각 `640×480`이며 데이터셋 카메라 해상도에는 영향을 주지 않습니다.
기본 편집 화면으로 실행하려면 `--layout default`를 추가합니다.
자세한 설명은 [PEN_LIFT_IL.md](PEN_LIFT_IL.md)의 시연 수집 항목을 참고하세요.

녹화 제어는 **record를 실행한 터미널에 아래 문자를 입력하고 Enter**를 누릅니다.
Isaac Sim 뷰포트의 단축키가 아닙니다.

| 입력 | 기능 |
|---|---|
| `r` | 녹화 시작. 새 명령이 들어오면 샘플 저장 시작 |
| `s` | 현재 에피소드를 성공 시연으로 저장 |
| `f` | 실패 시연으로 저장 |
| `u` | 성공 여부 미지정으로 저장 |
| `d` | 현재 에피소드 버리기 |
| `reset` | 저장/버리기 후 로봇과 큐브를 초기 상태로 복원 |
| `q` | 종료. 진행 중인 에피소드는 성공 여부 미지정으로 저장 |

권장 순서: `reset` → Leader 준비 → `r` → 시연 → `s` 또는 `f` → 다음 시연.
큐브 위치 등 작업 장면은 [scene.py](scene.py)의 `WorkcellCfg`에서 변경할 수 있습니다.

파일은 `isaaclab/datasets/omx_날짜시간.hdf5`로 생성됩니다. 매번 새 파일을 만들며
기존 파일을 덮어쓰거나 이어 쓰지 않습니다. 저장 위치를 직접 지정할 수도 있습니다.

```bash
./isaaclab/run.sh record --viz kit --rgb --dataset isaaclab/datasets/pick_001.hdf5
```

기본값은 제어/저장 `30 Hz`, 물리 `120 Hz`(펜 작업은 `480 Hz`), 손목 영상 `320×240 RGB`입니다.
펜 작업은 Speculative CCD와 접촉 솔버를 보강한 `--contact_profile robust`를 기본으로 사용합니다.
과거 녹화는 리플레이·정책 실행에서 기록 당시의 접촉 설정을 사용합니다.
새 수집은 `--gripper_profile precision`이 기본입니다. 팔·손목 추종을 강화하고
그리퍼 힘·속도를 낮추며 PhysX mimic으로 양쪽 손가락을 결합합니다.
설정 항목이 없는 과거 데이터·체크포인트는 `legacy` 구동을 복원합니다.
영상이 필요 없으면 `--rgb`를 생략합니다. `--rgb --width 640 --height 480`으로 해상도를 바꿉니다.
카메라는 USD에 만든 `link5/Robot_Camera`의 위치와 30° 장착 방향을 유지합니다.

명령이 0.5초 이상 끊기면 마지막 목표 위치를 유지하고 현재 에피소드를 미지정으로 저장합니다.
명령이 다시 들어오면 새 에피소드가 시작되어, 누락 구간이 한 시연 안에 섞이지 않습니다.
입력은 단일 즉시 목표점인 OMX Teleoperation용입니다. 시간 지정 다중점 trajectory는 거부합니다.

## 4. 데이터 확인

```bash
./isaaclab/run.sh inspect --dataset isaaclab/datasets/pick_001.hdf5
```

| 데이터 경로 (`data/demo_0/` 기준) | 내용 |
|---|---|
| `actions` | 적용한 절대 목표 관절각 `[T, 6]`, rad |
| `source_commands` | 속도·관절 제한 적용 전 Leader 명령 `[T, 6]`, rad |
| `obs/joint_pos`, `obs/joint_vel` | 명령 적용 **전** 관절각·각속도 `[T, 7]` |
| `obs/cube_pose` | 명령 적용 전 큐브 위치·자세 `[T, 7]` |
| `obs/wrist_rgb` | 선택적 영상 `[T, H, W, 3]`, uint8 |
| `initial_state` | 첫 샘플 직전 로봇·큐브 전체 상태 |
| `states` | 명령 적용 **후** 로봇·큐브 전체 상태 |
| `time`, `command_age` | 시뮬레이션 시각·입력 경과 시간, 초 |

액션 순서는 `joint1, joint2, joint3, joint4, joint5, gripper_joint_1`입니다.
두 번째 손가락의 목표각은 첫 번째의 음수이며, `precision`에서는 PhysX mimic 제약으로
실제 각도도 결합합니다. 관측에는 두 손가락이 모두 포함됩니다.
좌표는 m, 관절각은 rad, 속도는 m/s 또는 rad/s, 자세 쿼터니언 순서는 **XYZW**입니다.

`obs[t]`와 `actions[t]`를 학습 입력·정답 쌍으로 사용할 수 있습니다.
학습 시 에피소드 속성 `success="true"`인 시연을 선택할 수 있습니다.
프로젝트 전용 스키마 `omx-isaaclab-demo-v1`이며, LeRobot/robomimic 학습 도구에 직접 넣는
포맷은 아닙니다. 해당 학습기를 연결할 때 포맷 변환 또는 데이터 로더가 추가로 필요합니다.

HDF5는 프레임 단위로 디스크에 기록하고 완료한 에피소드마다 flush합니다.
강제 종료한 파일에 `_pending` 그룹이 남으면 미완료 시연이며 리플레이 대상에서 제외됩니다.
수집 데이터는 Git에 포함되지 않습니다.

## 5. 리플레이

중계와 Teleoperation 없이 저장한 데이터만으로 실행할 수 있습니다.
리플레이 도구는 실제 로봇에 명령을 발행하지 않습니다.

```bash
# 저장 상태를 복원해 시연 장면 재생: 로봇과 큐브 모두 복원
./isaaclab/run.sh replay --dataset isaaclab/datasets/pick_001.hdf5 --viz kit

# 저장 액션으로 물리 시뮬레이션을 다시 실행
./isaaclab/run.sh replay --dataset isaaclab/datasets/pick_001.hdf5 --mode actions --viz kit

# 특정 시연만 0.5배 속도로 재생
./isaaclab/run.sh replay --dataset isaaclab/datasets/pick_001.hdf5 --episode demo_0 --speed 0.5 --viz kit
```

기본 `states` 모드는 저장한 상태를 직접 복원합니다. `actions` 모드는 초기 상태부터
같은 명령으로 다시 물리를 계산하므로 접촉 상황에서는 오차가 생길 수 있습니다.
명령 모드는 끝날 때 관절 상태의 최대 재현 오차를 출력합니다.
리플레이는 현재 USD를 렌더링하며 저장된 RGB 동영상 파일을 재생하는 방식은 아닙니다.

데이터에는 USD 파일 지문을 저장합니다. 모델이 바뀌면 리플레이를 중단하므로 수집 당시
모델을 보관하세요. 저장소 위치를 옮겼다면 `--usd /새경로/omx_f/omx_f.usda`로 지정합니다.

## 장면의 물리 설정

기본 자산은 `open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda`입니다.
외부 환경 USD 다운로드 없이 로봇과 로컬 메시를 사용합니다.
아래 설정은 **새 시뮬레이션 장면에만** 적용하며 원본 USD는 수정하지 않습니다.

- 원본 URDF와 대조해 역방향으로 저장된 것이 확인된 관성 주축만 역회전합니다.
- 기본 `precision`은 첫 번째 손가락만 구동하고 두 번째는 PhysX mimic 제약으로 결합합니다.
- 펜 작업에서 손가락 충돌체는 `convexDecomposition`을 사용합니다.
- 마찰은 정지 `0.8`, 운동 `0.6`, 반발 `0`으로 설정합니다.
- joint1–3의 stiffness/damping은 `40 / 1.0`, 손목 joint4–5는 `20 / 0.5`입니다.
- 그리퍼 stiffness/damping은 `2.0 / 0.08`, 토크 제한 `0.08 N·m`, 속도 제한 `0.8 rad/s`입니다.
- 팔·손목의 토크 제한은 각각 `1.5 / 0.52 N·m`, 속도 제한은 `4.8 rad/s`입니다.

이 값은 시뮬레이션 튜닝값이며 실제 모터의 연속 운전 특성을 보정한 모델은 아닙니다.
`--gripper_profile legacy`는 종전 `10 / 0.3`, 두 손가락 독립 구동을 사용합니다.
`soft`는 그리퍼만 부드럽게 하고 팔·손목은 종전 gain을 유지하는 비교용 설정입니다.
그리퍼만 추가 조정할 때는 `--gripper_stiffness`, `--gripper_damping`,
`--gripper_effort`, `--gripper_velocity`를 사용합니다. 설정은 데이터에 저장되며
리플레이·학습 모델 실행에서 복원합니다. 서로 다른 구동 설정의 데이터 혼합은 거부합니다.

## 로봇 없이 자동 확인

```bash
./isaaclab/run.sh test

# 테스트용 사인파 입력으로 60프레임 저장. 실제 시연 데이터와 구분됩니다.
./isaaclab/run.sh record --input_source sine --auto_start --max_steps 60 \
  --rgb --dataset /tmp/omx_test.hdf5 --viz none

./isaaclab/run.sh replay --dataset /tmp/omx_test.hdf5 --mode actions --viz none
```

`--input_source sine`는 연결 검증 전용입니다. 실제 모방학습 시연으로 사용하지 않습니다.
경로가 다른 PC에서는 `ISAACSIM_PATH`, `ISAACLAB_PATH` 환경 변수로 설치 위치를 지정합니다.

펜 정책 평가에는 `--reset_mode demo --demo_dataset <수집 파일> --demo_episode demo_0`으로
시연과 같은 시작 자세·펜 위치를 사용하는 옵션이 있습니다. 고정 조건에서 성공을 확인한 뒤
`--randomize_demo_pen`으로 위치를 바꾸고, 접근 시연을 학습한 뒤 `--reset_mode home`으로
평가하세요. 기존 학습 결과와 새 TeleOp 데이터의 학습·평가 절차는 [PEN_LIFT_IL.md](PEN_LIFT_IL.md)에 있습니다.

그리퍼를 규칙 보정 없이 더 닫도록 재학습한 결과와 실행 명령은 [IL_Gripper_RESULTS_20261202.md](IL_Gripper_RESULTS_20261202.md)에 있습니다. 실물 리프트 성공은 아직 검증하지 않았습니다.

실물 손목 영상·관절·TeleOp 명령을 수집하고 교육 때 학습까지 연결하려면 [PEN_LIFT_Real.md](PEN_LIFT_Real.md)를 사용합니다. `record-real`은 실물 기록, `record`는 가상 로봇 기록입니다.
