# PEN LIFT IL — 실제 Leader TeleOp로 시연 수집하고 모방학습하기

실제 손목 카메라와 실제 Follower를 기록하는 새 교육용 경로는 [PEN_LIFT_Real.md](PEN_LIFT_Real.md)에 있습니다. 이 문서의 기존 `record` 경로는 실제 Leader로 조작하는 **가상 Follower** 데이터를 수집합니다.

작성 기준: 2026-12-02. 이 문서만으로 환경 준비 → 수집 → 데이터 확인 → 리플레이 → 학습 → 정책 평가를 진행합니다.

사람 시연과 별도로 룰 기반 가상 시연을 생성하는 새 실험은 [IL_Virtual.md](IL_Virtual.md), 실물 카메라·Follower 배포는 [PEN_LIFT_Deploy.md](PEN_LIFT_Deploy.md)를 참고하세요.

모방학습 모델에서 실행 중 보정을 강화학습하는 후속 절차는 [PEN_LIFT_RL.md](PEN_LIFT_RL.md)에 있습니다. 흔들림·마찰 변화 조건의 학습과 BC/RL 비교 평가, 이후 실물 적용 준비를 다룹니다.

이번 목표는 **사람이 실제 OMX-AI Leader를 조작해 Isaac Lab의 가상 Follower로 펜을 집고, 그 시연으로 모델을 학습하는 것**입니다. 저장되는 손목 RGB·관절 상태·펜 상태는 시뮬레이터의 데이터입니다. 실제 Leader의 명령이 시연 입력이며, 실물 Follower의 카메라·센서 데이터를 녹화하는 구성은 아닙니다.

학습과 정책 실행은 이 컴퓨터의 `~/isaacsim`, `~/IsaacLab`을 사용합니다. uv·conda·별도 가상환경은 사용하지 않습니다. 아래 명령의 시작 위치는 `~/open_manipulator`입니다.

## 1. 기존 학습 결과에서 이어갈 부분

2026-11-26 실험에서 확인한 결과입니다. **새로 수집할 사람 TeleOp 데이터의 학습 성능과 구분합니다.**

| 항목 | 확인된 내용 |
|---|---|
| 기존 성공 데이터 | 기구학 생성기로 만든 자동 시연 16개, 3536프레임 |
| 성공한 방식 | 초기 손목 RGB와 초기 관절 상태에서 전체 목표각 시퀀스를 한 번에 예측 |
| 학습·검증 | 시연 12개 학습 / 4개 검증, 1500 epoch, 최적 epoch 1499 |
| 물리 실행 평가 | 검증 시작 조건 1회 + 새 초기화 3회, 총 4/4 성공 |
| 리프트 | 펜 전체의 최저점을 약 6.19~6.26cm 올리고 0.5초 유지 |
| 적용 범위 | 고정 로봇 초기 자세, 펜 XY ±4mm 및 yaw ±0.04rad |
| 남은 제한 | 실행 도중 펜 이동·실패에 대한 시각 재계획과 복구는 지원하지 않음 |

이전의 한 프레임 목표 예측 및 재계획 chunk 모델은 경로 이탈·하강 정체·단계 전환 문제로 성공 기준을 통과하지 못했습니다. 이번 가이드에서는 성공했던 **전체 동작 예측 방식**부터 사람 TeleOp 데이터에 적용합니다. 자동 시연에서의 성공이 사람 시연에서도 같은 결과를 보장하지는 않습니다.

기존 체크포인트가 이 컴퓨터에 남아 있다면, 수집 전에 기준 동작을 확인할 수 있습니다. 이 실행은 사람 TeleOp 데이터로 새로 학습한 모델의 평가가 아닙니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh policy \
  --checkpoint isaaclab/checkpoints/pen_trajectory_contact_20261126/best.pt \
  --episodes 3 --episode_seconds 15 --seed 100 --audit_contacts --viz kit
```

체크포인트·데이터셋·평가 JSON은 Git에서 제외되는 생성 파일입니다. 새로 clone한 저장소에는 없을 수 있으며, 아래 수집 절차는 기존 체크포인트 없이 진행할 수 있습니다.

## 2. 구성과 유지할 설정

```text
사람 → 실제 Leader
       → /leader/joint_trajectory (ROS 2)
       → 호스트 relay → localhost UDP:15339
       → Isaac Lab의 가상 Follower
       → 손목 RGB + 관절 상태 + 적용 목표각 + 성공 판정 → HDF5
       → 모방학습 → Isaac Lab에서 정책 평가
```

| 항목 | 이 가이드의 설정 |
|---|---|
| ROS 통신 | Cyclone DDS, ROS_DOMAIN_ID=39 |
| ROS 환경 | 호스트 /opt/ros/jazzy, 로봇 bringup은 Docker |
| 제어·저장 | 30Hz |
| 물리 | 480Hz, contact_profile=robust |
| 카메라 | USD에 장착된 손목 카메라, 320×240 RGB |
| 펜 | 저장소 루트 monami_153.usda, 약 5g |
| 로봇 자산 | open_manipulator_description/urdf/omx_f/omx_f/omx_f.usda |
| 펜 초기 중심 | (0.24, 0)m 주변, reset마다 XY ±4mm / yaw ±0.04rad |
| 구동 | gripper_profile=precision |

`precision` 프로파일의 stiffness / damping은 팔 joint1–3 `40 / 1.0`, 손목 joint4–5 `20 / 0.5`, 그리퍼 `2.0 / 0.08`입니다. 그리퍼 주동축 토크·속도 제한은 `0.08N·m / 0.8rad/s`이며, 종동축은 PhysX mimic으로 결합합니다. 손가락 충돌체는 Convex Decomposition을 사용합니다. 변경은 생성하는 Isaac Lab 장면에 적용되며 원본 USD를 수정하지 않습니다.

바닥에 약간 닿는 동작 자체는 실패 조건으로 삼지 않습니다. 작업면 충돌·마찰은 유지하고, 펜을 실제로 잡아 드는 성공 기준도 유지합니다. 자동 생성기에서 성공했던 TCP 높이 9.5mm는 참고값이며, 아래 TeleOp 녹화에는 `--grasp_z` 옵션을 사용하지 않습니다. Leader로 접근 높이를 직접 조절합니다.

## 3. Docker·USB·ROS 준비

### 3.1 컨테이너 실행

로컬 Cyclone DDS 이미지가 준비된 경우 호스트에서 실행합니다.

```bash
cd ~/open_manipulator
docker compose -f docker/docker-compose.yml up -d --pull never
./docker/container.sh enter
```

최초 실행이거나 Dockerfile 변경을 아직 반영하지 않았다면 먼저 로컬 이미지를 빌드합니다.

```bash
cd ~/open_manipulator
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml up -d --force-recreate --pull never
```

재생성 전에는 볼륨 밖의 컨테이너 내부 변경을 보관하세요. `container.sh start`는 배포 이미지를 pull하므로 이 가이드에서는 위 Compose 명령을 사용합니다.

컨테이너 셸에서는 다음 설정을 사용합니다.

```bash
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source /root/ros2_ws/install/setup.bash
echo "$ROS_DOMAIN_ID"
echo "$RMW_IMPLEMENTATION"
```

예상 출력은 `39`와 `rmw_cyclonedds_cpp`입니다. 이 구성은 별도의 Zenoh 데몬을 사용하지 않습니다.

### 3.2 Leader / Follower USB 확인

호스트에서 장치를 확인합니다.

```bash
ls -al /dev/serial/by-id/
```

현재 저장소에 설정된 ID는 다음과 같습니다.

| 역할 | /dev/serial/by-id/ 아래 장치 이름 |
|---|---|
| Leader | usb-ROBOTIS_OpenRB-150_9FDE537C50323952582E3120FF07290F-if00 |
| Follower | usb-ROBOTIS_OpenRB-150_A3DED38050323952582E3120FF060128-if00 |

`ttyACM0` / `ttyACM1` 번호는 연결 순서에 따라 바뀔 수 있으므로 전체 by-id 경로를 사용합니다. 장치 구분이 필요하면 bringup을 종료한 상태에서 Leader USB-C를 분리했을 때 사라지는 ID를 확인하고 다시 연결합니다.

보드를 교체했다면 아래 launch의 `port_name` 기본값을 현재 ID로 맞춥니다.

- `open_manipulator_bringup/launch/omx_l_leader_ai.launch.py`: Leader
- `open_manipulator_bringup/launch/omx_f_follower_ai.launch.py`: TeleOp Follower
- `open_manipulator_bringup/launch/omx_f.launch.py`: Follower 단독 실행

launch를 수정한 경우 컨테이너에서 반영합니다.

```bash
cd /root/ros2_ws
colcon build --symlink-install --packages-select open_manipulator_bringup
source install/setup.bash
ls -al /dev/serial/by-id/
```

같은 저장소가 컨테이너의 `/root/ros2_ws/src/open_manipulator`에 마운트됩니다. 포트 설정만 바꿨다면 Docker 이미지를 다시 빌드할 필요는 없습니다.

## 4. 터미널 A — 실제 Leader TeleOp 실행

호스트에서 컨테이너에 진입하고 기존 TeleOp launch를 실행합니다.

```bash
cd ~/open_manipulator
./docker/container.sh enter
```

컨테이너 안에서:

```bash
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
source /root/ros2_ws/install/setup.bash
ros2 launch open_manipulator_bringup omx_ai.launch.py
```

이 launch는 실제 Follower도 움직입니다. 수집되는 학습 관측은 Isaac Lab의 가상 Follower에서 가져옵니다.

가상 Follower 수집에 Leader만 사용할 경우에는 위 전체 TeleOp launch 대신 `ros2 launch open_manipulator_bringup omx_l_leader_ai.launch.py`를 선택할 수 있습니다. 두 launch를 중복 실행하지 마세요. Leader 전용 launch를 실행하는 것만으로 이미 별도로 실행 중인 Follower 서비스가 종료되지는 않습니다.

## 5. 터미널 B — 호스트에서 명령 중계

새 호스트 터미널에서 ROS 토픽부터 확인합니다.

```bash
cd ~/open_manipulator
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

ros2 topic echo /leader/joint_trajectory --once
```

Leader를 움직였을 때 `joint1`~`joint5`, `gripper_joint_1`의 위치 명령이 보이는지 확인합니다. 호스트에 Cyclone DDS RMW가 없으면 `sudo apt install ros-jazzy-rmw-cyclonedds-cpp`로 설치합니다.

같은 터미널에서 중계를 시작하고 유지합니다.

```bash
./isaaclab/run.sh relay --topic /leader/joint_trajectory --port 15339
```

기본 메시지 타입은 `trajectory_msgs/msg/JointTrajectory`입니다. 중계기는 관절 순서를 정렬해 6개 절대 목표각을 rad 단위로 전달합니다. 현재 구현은 시간 지연이 없는 단일 trajectory point를 지원합니다.

이 경로는 relay가 Isaac Lab으로 직접 전달하므로 `trajectory_to_isaac.py`와 USD의 ROS OmniGraph를 추가로 연결하지 않습니다. 같은 UDP 포트에는 하나의 record 프로세스만 실행합니다.

## 6. 터미널 C — 사람이 조작하는 시연 녹화

새 호스트 터미널에서 실행합니다. 파일이 이미 존재하면 `_002` 등 새 이름을 사용하고 이후 명령의 데이터 경로도 같이 바꿉니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh record \
  --task pen_lift --input_source udp --port 15339 \
  --gripper_profile precision --contact_profile robust \
  --control_hz 30 --physics_hz 480 \
  --rgb --width 320 --height 240 \
  --position_jitter 0.004 --yaw_jitter 0.04 --seed 43 \
  --auto_save_success --viz kit \
  --dataset isaaclab/datasets/pen_teleop_001.hdf5
```

새 Isaac Lab 장면이 열리고 Play가 자동 시작됩니다. Top / Front / Overview / Robot Camera의 4분할 화면을 사용하고 Stage·Layer·Property 등 편집 패널은 숨깁니다. 기본 편집 화면은 `--layout default`로 선택할 수 있습니다.

`Leader commands received.` 로그와 가상 로봇의 추종을 확인합니다. 손목 영상에서 펜과 두 손가락이 보이는지도 확인합니다. 이 명령에서 저장하는 영상은 해당 손목 카메라의 RGB이며, USB 카메라 ROS 토픽은 수집하지 않습니다.

### 6.1 매 시연의 시작 자세 맞추기

가상 Follower의 기본 시작 목표는 다음과 같습니다.

```text
[joint1, joint2, joint3, joint4, joint5, gripper_joint_1]
[0.0,    -0.8,   0.8,    0.7,    0.0,    0.4] rad
```

Leader를 움직여 가상 로봇을 이 자세 근처로 준비합니다. 토픽 값은 컨트롤러의 관절 방향 변환을 거친 명령이므로, Leader의 기계적인 관절 방향과 숫자 부호가 같다고 가정하지 말고 화면과 명령 값을 함께 확인합니다.

`reset` 후에도 유효한 Leader 명령은 즉시 다시 적용됩니다. reset 상태로 로봇이 고정되는 기능은 없습니다. **Leader를 시작 자세 근처에 둔 뒤 reset하고**, 크게 움직이지 않는 것을 확인한 다음 녹화를 시작합니다.

같은 초기 자세에서 시작하는 시연을 먼저 수집해야 기본 home reset 평가와 연결할 수 있습니다. 이미 펜 가까이 접근한 뒤 녹화를 시작하면 접근 동작이 학습에서 빠집니다.

### 6.2 한 번의 시연 순서

아래 입력은 **record를 실행한 터미널에 입력하고 Enter**를 누릅니다. 뷰포트 단축키가 아닙니다.

1. Leader를 시작 자세로 준비합니다. 이전 시연이 남아 있으면 저장하거나 버립니다.
2. `reset` 입력: 로봇·펜 초기화. 첫 시연도 reset해서 설정한 위치·방향 변화를 적용합니다.
3. 시작 자세가 안정적이고 펜이 바닥에 놓여 있으면 `r` 입력.
4. 바로 접근 → 천천히 하강 → 그리퍼 닫기 → 위로 들기 순서로 시연합니다.
5. 양쪽 손가락으로 잡고 펜 전체를 3cm 이상 올려 0.5초 유지합니다.
6. `Verified pen lift saved.` 로그를 확인합니다. 녹화는 자동으로 멈춥니다.
7. Leader를 시작 자세로 되돌리고 다음 reset → r로 진행합니다.
8. 수집을 마치면 `q` 입력으로 파일을 닫습니다.

가벼운 바닥 접촉 자체는 실패가 아닙니다. 화면에서 그리퍼가 펜을 실제로 잡았는지 확인하고, 손가락이 목표에 도달하기 전에 들어 올리지 않습니다. 물리 속도가 Leader 움직임을 따라가지 못하면 조작 속도를 낮춥니다.

| 터미널 입력 | 동작 |
|---|---|
| r | 새 명령이 유효할 때 녹화 시작 |
| s | 성공 저장. 펜 작업은 자동 성공 판정이 이미 충족되어야 허용 |
| f | 실패 저장, 다음 시연 준비 |
| u | 성공 여부 미지정으로 저장 |
| d | 현재 녹화 중 시연 버리기 |
| reset | 녹화가 끝났을 때 장면 초기화 |
| q | 종료. 진행 중 시연은 성공 미지정으로 저장 |

자동 성공 저장을 켰다면 성공 후 `s`를 추가로 입력할 필요는 없습니다. 실패·미지정 시연은 파일에 보관할 수 있지만 기본 학습에서는 제외됩니다. `d`는 현재 녹화만 버리며 이미 저장된 시연을 삭제하지 않습니다.

### 6.3 성공 기준과 데이터 품질

성공은 펜 중심 높이가 아니라 **회전된 펜 전체의 최저점**을 기준으로 판정합니다. 최저점 3cm 이상, 양손가락 접촉 힘 각각 0.002N 초과, 수직 속도 절댓값 0.15m/s 미만을 0.5초 유지해야 합니다. 던져서 잠깐 떠오르거나 한 손가락만 닿는 상태는 이 기준을 만족하지 않습니다.

우선 동일한 시작 자세와 좁은 펜 위치 범위에서 깨끗한 성공 시연 10개를 첫 수집 목표로 잡고, 이후 20~30개 이상으로 늘려 비교합니다. 이는 수집 계획이며 성공률을 보장하는 개수는 아닙니다. 고정 위치부터 점검하려면 새 파일에 `--position_jitter 0 --yaw_jitter 0`으로 수집하고, 위치 변화를 주는 파일과 구분해 보관합니다.

전체 동작 예측 모델은 다음 시연 조건이 특히 중요합니다.

- 녹화 시작 후 오래 기다리지 않고 접근합니다. 들어 올린 상태에서 녹화를 시작하지 않습니다.
- 접근·하강·닫힘·리프트의 순서와 전체 소요 시간을 가능한 비슷하게 맞춥니다.
- 초반에는 여러 번 재시도해 겨우 성공한 긴 시연보다 한 번에 집는 시연을 모읍니다.
- 실행 중 멈춘 채 기다리는 긴 구간은 줄입니다. 현재 학습기는 사람 시연을 자동으로 시간 정렬하거나 속도를 통일하지 않습니다.
- 다른 날짜의 세션에서도 시작 자세·카메라·물리 설정을 유지하고 새 파일에 저장합니다.

명령이 0.5초 이상 끊기면 현재 시연을 미지정으로 저장하고 샘플 저장을 멈춥니다. 녹화가 armed 상태이면 명령 복구 후 새 시연이 시작될 수 있습니다. 중간에 끊긴 구간을 성공 시연 하나로 취급하지 말고 파일을 확인한 뒤 새로 시연합니다.

## 7. 데이터 확인과 리플레이

수집이 끝나 `q`로 파일이 닫힌 뒤 확인합니다. 리플레이·학습 전에 record를 종료합니다.

```bash
cd ~/open_manipulator
./isaaclab/run.sh inspect --dataset isaaclab/datasets/pen_teleop_001.hdf5
```

확인할 항목은 `input_source: udp`, `rgb: true`, `task: pen_lift`, `gripper_profile: precision`, `physics_hz: 480` 및 각 시연의 `complete=True` / `success=true`입니다. `task/lift_success`에도 실제 성공 판정이 있어야 학습에 선택됩니다.

| HDF5 경로: data/demo_N/ 기준 | 내용 |
|---|---|
| actions | 시뮬레이터에 적용한 절대 목표각 [T, 6], 학습 정답 |
| source_commands | 속도·관절 제한 적용 전 Leader 명령 |
| obs/joint_pos, obs/joint_vel | 명령 적용 전 가상 로봇의 상태 [T, 7] |
| obs/wrist_rgb | 명령 적용 전 손목 RGB [T, 240, 320, 3] |
| obs/pen_pose | 관측 시점의 펜 위치·자세. 정책 입력으로 사용하지 않음 |
| initial_state / states | 첫 샘플 직전 상태 / 명령 적용 후 상태 |
| task/clearance, task/finger_forces, task/lift_success | 펜 최저점 높이·양쪽 접촉 힘·성공 판정 |

액션 순서는 `joint1, joint2, joint3, joint4, joint5, gripper_joint_1`이며, 두 번째 손가락은 mimic 결합으로 반대로 움직입니다. 단위는 m / rad / s, 쿼터니언은 XYZW입니다. 미완료 `_pending` 그룹은 학습하지 않습니다.

시연 화면을 확인합니다.

```bash
./isaaclab/run.sh replay \
  --dataset isaaclab/datasets/pen_teleop_001.hdf5 \
  --episode demo_0 --mode states --rgb --viz kit
```

저장 목표각으로 물리를 다시 계산해 확인합니다.

```bash
./isaaclab/run.sh replay \
  --dataset isaaclab/datasets/pen_teleop_001.hdf5 \
  --episode demo_0 --mode actions --rgb --viz kit
```

states 모드는 저장 상태를 복원한 화면이고, actions 모드는 새로 계산한 동작입니다. 현재 replay의 actions 모드는 최대 관절 재현 오차를 출력하며 리프트 성공을 새로 자동 판정하지는 않습니다. 저장 상태가 성공처럼 보이는 것만으로 물리 재실행이나 학습 정책이 성공했다고 판단하지 않습니다.

USD·펜 파일 지문과 기록 당시 물리 설정을 확인하므로, 자산을 바꿨다면 수집 당시 버전을 보관합니다. `demo_0`이 실패 시연이면 inspect에서 성공 시연 번호를 골라 바꿉니다.

## 8. 사람 TeleOp 데이터로 학습

### 8.1 시연 길이에 맞춰 구간 길이 계산 후 학습

기존 성공 모델의 `256`은 약 7.4초 길이 자동 시연에 맞춘 값입니다. 사람 시연이 더 길면 그대로 사용할 수 없습니다. `--episode_start_only`는 선택된 가장 긴 성공 시연 전체를 담는 구간 길이가 필요합니다.

아래 블록은 **사람 TeleOp 성공 시연만 선택**하고 가장 긴 길이를 32프레임 단위로 올림해 H를 계산합니다. H는 최소 256이며, 계산에 실패하면 학습을 실행하지 않습니다. 이 블록을 한 번에 실행합니다.

```bash
cd ~/open_manipulator
TELEOP_DATASET=isaaclab/datasets/pen_teleop_001.hdf5
TELEOP_OUTPUT=isaaclab/checkpoints/pen_teleop_001

TELEOP_HORIZON=$(~/isaacsim/python.sh - "$TELEOP_DATASET" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, str(Path("isaaclab").resolve()))
from vision import select_episodes

episodes, metadata = select_episodes([Path(sys.argv[1]).resolve()])
if len(episodes) < 2:
    raise ValueError("검증 분리를 위해 성공 시연이 최소 2개 필요합니다. 먼저 10개 정도 수집하세요.")
longest = max(count for _, _, count in episodes)
print(max(256, ((longest + 31) // 32) * 32))
PY
) &&
./isaaclab/run.sh train \
  --dataset "$TELEOP_DATASET" \
  --policy chunk --chunk_size "$TELEOP_HORIZON" --execute_steps "$TELEOP_HORIZON" \
  --episode_start_only --history 3 --image_size 128 \
  --epochs 1500 --batch_size 16 --validation_fraction 0.25 --seed 42 \
  --joint_noise_std 0.003 --velocity_noise_std 0.01 \
  --cache_images \
  --output "$TELEOP_OUTPUT"
```

출력 폴더도 기존 파일을 덮어쓰지 않습니다. 재학습할 때 `TELEOP_OUTPUT`을 새 이름으로 바꾸고 아래 평가 명령의 폴더도 맞춥니다.

이 명령에는 `--allow_scripted_data`와 `--allow_test_data`를 넣지 않습니다. 기본 선택기는 `input_source=udp`인 사람 시연 중 성공 라벨과 실제 리프트 성공 판정이 모두 있는 시연을 고릅니다. 성공 판정이 처음 충족된 프레임까지만 사용합니다.

예를 들어 최장 성공 시연이 420프레임이면 H=448이고 30Hz 기준 약 14.93초입니다. 긴 대기 구간 때문에 H가 지나치게 커졌다면 대기 없이 시연을 다시 모으는 편이 먼저입니다.

### 8.2 이 모델이 학습하는 것

시연마다 첫 손목 영상·첫 관절 상태를 입력하고, 해당 시연 전체의 절대 관절 목표를 정답으로 사용합니다. 첫 영상의 이력을 채우므로 `history=3`이어도 초기 영상은 반복해서 들어갑니다. epoch당 학습 샘플 수는 성공 시연의 학습 분할 개수이며 전체 프레임 수가 아닙니다.

정답 시퀀스보다 긴 부분은 마지막 성공 목표로 채웁니다. 실행할 때는 한 번 예측한 구간을 순서대로 실행하고 마지막 목표를 유지합니다. 미래 영상이나 정답 펜 위치를 입력하지 않으며, 실행 중 영상 재계획과 재집기 기능은 없습니다.

학습은 RGB+관절 상태를 사용하는 CNN 기반 behavior cloning입니다. ACT Transformer, LeRobot 학습기 또는 강화학습을 실행하는 명령이 아닙니다. 경과시간을 입력하는 `--time_conditioned` 옵션도 이 전체 동작 모델에는 사용하지 않습니다.

### 8.3 생성 파일과 검증 분할

```text
isaaclab/checkpoints/pen_teleop_001/
  best.pt        검증 오차가 가장 낮은 모델
  last.pt        마지막 epoch의 모델
  config.json    입력 파일·옵션·학습/검증 시연 목록
  metrics.jsonl  epoch별 학습·검증 오차
```

시연 전체를 학습 또는 검증으로 나눕니다. 같은 시연의 앞뒤 프레임을 나눠 검증하지 않습니다. `config.json`의 `validation_episodes`가 실제 검증 시연 목록입니다. 모델 선택은 검증 오차를 사용하지만, 성공 여부는 아래 물리 실행으로 따로 확인합니다.

여러 녹화 파일을 함께 사용하려면 같은 물리·구동·카메라 조건을 유지하고, H 계산의 select_episodes 경로 목록과 train의 `--dataset` 목록을 모두 확장합니다. 설정이 다른 파일의 혼합은 호환성 검사에서 중단될 수 있습니다. 처음에는 사람 시연만으로 기준 결과를 만든 뒤, 자동 생성 시연 혼합은 별도 실험으로 구분하세요.

## 9. 새로 학습한 모델 평가

평가에는 Leader와 ROS relay가 필요하지 않습니다. 녹화를 종료한 상태에서 호스트에서 실행합니다.

### 9.1 검증 시연의 초기 상태에서 평가

아래 코드는 `config.json`에서 **첫 검증 시연을 자동 선택**하고, H/30에 5초를 더한 제한 시간으로 평가합니다. 이 가이드의 수집 제어 주기 30Hz를 기준으로 계산합니다. 폴더명을 바꿨다면 `folder`도 수정합니다.

```bash
cd ~/open_manipulator
python3 - <<'PY'
from pathlib import Path
import json
import math
import subprocess

folder = Path("isaaclab/checkpoints/pen_teleop_001")
config = json.loads((folder / "config.json").read_text())
dataset, episode, _ = config["validation_episodes"][0]
seconds = math.ceil(config["chunk_size"] / 30) + 5
command = [
    "./isaaclab/run.sh", "policy",
    "--checkpoint", str(folder / "best.pt"),
    "--reset_mode", "demo", "--demo_dataset", dataset, "--demo_episode", episode,
    "--episodes", "1", "--episode_seconds", str(seconds),
    "--audit_contacts", "--viz", "kit",
]
print(f"검증 시연: {episode}, 제한 시간: {seconds}초", flush=True)
subprocess.run(command, check=True)
PY
```

이때 복원하는 데이터는 시연의 초기 상태입니다. `action_source=policy`로 모델의 예측을 실행하며 정답 액션을 제어 입력으로 전달하지 않습니다. 반복 실행만 늘리기보다 다른 검증 시연도 확인합니다. `config.json`의 목록에서 dataset / episode를 골라 위 변수에 지정할 수 있습니다.

### 9.2 새 home reset과 새 펜 위치에서 평가

수집 위치 생성에 사용한 seed 43과 다른 seed 100으로 5회 실행하는 예입니다. 펜 위치 변화와 물리·구동 설정은 학습 메타데이터에서 복원합니다.

```bash
cd ~/open_manipulator
TELEOP_OUTPUT=isaaclab/checkpoints/pen_teleop_001
TELEOP_SECONDS=$(python3 -c 'import json,math,sys; c=json.load(open(sys.argv[1])); print(math.ceil(c["chunk_size"]/30)+5)' "$TELEOP_OUTPUT/config.json")

./isaaclab/run.sh policy \
  --checkpoint "$TELEOP_OUTPUT/best.pt" \
  --episodes 5 --episode_seconds "$TELEOP_SECONDS" --seed 100 \
  --audit_contacts --viz kit
```

demo 초기 상태에서만 성공하고 home에서 실패하면 녹화 시작 자세와 PEN_HOME의 차이를 먼저 확인합니다. 정책은 한 번 예측하므로, 학습에 없던 자세에서 복구하는 능력이 자동으로 생기지는 않습니다.

### 9.3 원본 명령 물리 재실행과 비교

같은 학습 모델·검증 초기 상태 평가에 `--action_source recorded`를 추가하면 저장 목표각을 물리로 재실행할 수 있습니다. 이 결과는 학습 정책 성공률에 포함하지 않습니다. 9.1의 command 목록에 `"--action_source", "recorded"`를 추가해 비교합니다.

```text
저장 상태 재생 → 시연 파일이 어떻게 기록됐는지 확인
원본 명령 물리 재실행 → 그 명령으로 물리적인 파지가 재현되는지 확인
학습 모델 실행 → 모델이 새로 예측한 명령으로 파지되는지 확인
```

### 9.4 평가 로그 읽기

기본 리포트는 `isaaclab/reports/pen_eval_*.json`에 새 이름으로 저장됩니다.

| 필드 | 확인할 내용 |
|---|---|
| action_source | 모델 평가는 policy / 원본 명령 검사는 recorded |
| episode_start_only | 이번 전체 동작 예측 모델은 true |
| observation_inputs | initial_wrist_rgb_history, initial_joint_pos, initial_joint_vel |
| episodes[].plan_predictions | 이번 모델은 에피소드당 1 |
| episodes[].success | 리프트 유지 조건까지 충족했는지 |
| episodes[].max_clearance_m / episodes[].max_supported_hold_s | 최저점 높이 / 양손가락 접촉 등을 만족한 유지 시간 |
| episodes[].contact_audit.frames | 목표각·실제각·접촉 힘·분리 거리 |
| episodes[].contact_audit.max_detected_overlap_m | 측정된 최대 손가락–펜 충돌체 겹침, 단위 m |

접촉 분리 거리가 없으면 겹침 값이 null일 수 있습니다. 이는 관통이 없다는 증거가 아닙니다. 현재 깊이 감사는 손가락–펜 접촉을 측정하며 그리퍼가 바닥을 긁는 정도를 정량 측정하는 기능은 아닙니다.

## 10. 문제가 생길 때 확인할 순서

| 증상 | 확인·조치 |
|---|---|
| Leader 토픽이 안 보임 | Docker bringup 로그·USB ID·양쪽 ROS_DOMAIN_ID=39 및 Cyclone DDS 확인 |
| 호스트 ROS 토픽만 안 보임 | 호스트 ROS source·Cyclone DDS 패키지 확인. RMW를 바꿨다면 ros2 daemon stop 후 다시 조회 |
| Waiting for fresh leader commands | relay 유지 여부·포트 15339·유효한 관절 이름·명령 timeout 확인 |
| relay가 명령을 거부함 | 단일 즉시 trajectory point인지 확인. 여러 점·시간 지정 trajectory는 현재 중계기에서 거부 |
| reset 직후 로봇이 다른 자세로 이동 | Leader 명령이 계속 적용 중. Leader부터 시작 자세로 맞추기 |
| Lift not verified / 성공 저장 안 됨 | 펜 전체 3cm·양쪽 접촉·0.5초 유지·속도 조건 확인 |
| 성공 학습 데이터가 없다는 오류 | input_source=udp, success=true, task/lift_success, 손목 RGB 및 초기부터 들어 있지 않은 시연인지 확인 |
| chunk_size가 짧다는 오류 | 데이터 파일을 바꾼 뒤 H도 다시 계산. 256을 고정해서 사용하지 않기 |
| 기본 자세와 시연 시작이 다르다는 경고 | 접근 전부터 녹화하고 시작 자세를 통일. 우선 demo reset으로 평가 |
| 원본 명령 물리 재실행부터 실패 | 파일·자산 지문·기록 당시 설정·실제 그리퍼 파지 위치부터 확인 |
| 원본은 성공하지만 모델은 실패 | 초기 자세·시연 타이밍·예측 목표각 오차 점검. epoch만 늘리기보다 일관된 시연 추가 |
| 더 넓은 위치 또는 움직이는 펜에서 실패 | 현재 검증 범위 밖. 위치별 시연 확장과 실행 중 재계획·복구 정책은 다음 단계 |

## 11. 이번 단계의 완료 기준

사람 TeleOp 성공 시연 수와 실제 검증 분할을 확인하고, 원본 명령 물리 재실행 → 검증 시작 상태의 모델 평가 → 새 home reset 평가를 차례로 기록합니다. 자동 시연 모델의 과거 4/4 결과를 새 사람 시연 모델의 결과로 사용하지 않습니다.

처음에는 고정 자세와 XY ±4mm의 작은 범위에서 사람이 수집한 데이터로 리프트를 재현하는 것을 목표로 합니다. 이후 위치·방향과 초기 자세를 넓히고, 실패 복구·실행 중 시각 피드백·실물 카메라 데이터·실제 로봇 정책 적용을 별도 단계로 확장합니다.

