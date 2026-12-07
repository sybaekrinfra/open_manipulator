# Docker 실행 및 ROS_DOMAIN_ID 설정

모든 호스트 명령은 저장소 루트(`open_manipulator`)에서 실행합니다.

## ROS_DOMAIN_ID가 30으로 나오는 이유

`./docker/container.sh start`는 로컬 Dockerfile을 빌드하지 않고
`robotis/open-manipulator:5.1.4` 배포 이미지를 pull해서 실행합니다.
따라서 로컬 Dockerfile을 수정해도 배포 이미지 내부의 설정은 바뀌지 않습니다.

## Cyclone DDS / ROS_DOMAIN_ID=39로 빌드 및 실행

다음 두 파일의 설정을 확인합니다. 현재 로컬 파일에는 39가 지정되어 있습니다.

- `docker/Dockerfile`: `ROS_DOMAIN_ID=39`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` 설정 및 Cyclone DDS 패키지 설치
- `docker/s6-services/common/ros2_service_run.sh`: `export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-39}` 설정

Compose에서도 도메인 `39`와 `rmw_cyclonedds_cpp`를 지정합니다.
기존 Zenoh 이미지에는 Dockerfile 변경이 반영되지 않으므로 아래처럼 다시 빌드합니다.

로컬 이미지를 빌드하고 컨테이너를 재생성합니다.

> 컨테이너 재생성 시 볼륨에 저장되지 않은 컨테이너 내부 변경은 사라집니다.
> 필요한 파일은 먼저 백업하세요. 빌드는 시간이 걸릴 수 있습니다.

```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml up -d --force-recreate --pull never
./docker/container.sh enter
```

컨테이너 안에서 설정을 확인합니다.

```bash
echo "$ROS_DOMAIN_ID"
# 예상 출력: 39
echo "$RMW_IMPLEMENTATION"
# 예상 출력: rmw_cyclonedds_cpp
```

이후 로컬 빌드 이미지를 다시 실행할 때는 다음 명령을 사용합니다.
`container.sh start`를 사용하면 배포 이미지를 다시 pull할 수 있습니다.

```bash
docker compose -f docker/docker-compose.yml up -d --pull never
./docker/container.sh enter
```

Dockerfile이나 이미지에 포함되는 서비스 스크립트를 변경했다면 빌드 및
컨테이너 재생성 절차를 다시 실행합니다.

## 최초 설정: Leader / Follower USB 포트 식별

[ROBOTIS ROS 2 Setup 가이드](https://docs.robotis.com/docs/systems/omx/quick_start_guide/setup_guide/ros2_setup/)의
포트 설정 절차입니다. 보드를 교체하거나 다른 OMX를 연결할 때도 다시 확인합니다.
USB 케이블을 분리하기 전에 실행 중인 Teleoperation / bringup을 `Ctrl+C`로 종료합니다.

### 1. USB-C 케이블을 뽑아 Leader와 Follower 구분

Leader와 Follower의 USB-C를 모두 연결한 상태에서 **호스트 터미널**에서 확인합니다.

```bash
ls -al /dev/serial/by-id/
```

`usb-ROBOTIS_OpenRB-150_...-if00` 형태의 장치 이름을 기록합니다.
이제 **Leader USB-C만 뽑고**, 같은 명령을 다시 실행합니다.

```bash
ls -al /dev/serial/by-id/
```

- 목록에서 사라진 OpenRB 장치가 **Leader**입니다.
- OMX 한 쌍만 연결했다면 남아 있는 OpenRB 장치가 **Follower**입니다.
- 다른 OpenRB 보드도 연결되어 있다면, 공식 가이드처럼 Leader만 연결한 상태와
  Follower만 연결한 상태에서 각각 확인해 구분합니다.

확인 후 Leader USB-C를 다시 연결하고 두 장치가 모두 보이는지 확인합니다.
설정에는 `/dev/ttyACM0` 같은 연결 순서에 따라 바뀌는 번호 대신,
`/dev/serial/by-id/` 아래의 **전체 장치 경로**를 사용합니다.
같은 보드를 사용하는 동안 이 ID는 유지되며, `ttyACM0` / `ttyACM1` 번호가 바뀌면
링크가 가리키는 대상만 바뀝니다. 보드를 교체하면 새 ID를 확인해 아래 설정을 갱신합니다.

### 2. 각 launch 파일의 port_name 수정

현재 저장소는 호스트의 `~/open_manipulator`에 있으므로, **호스트에서** 다음 파일을 엽니다.

```bash
# Leader
nano ~/open_manipulator/open_manipulator_bringup/launch/omx_l_leader_ai.launch.py

# Follower: Teleoperation용
nano ~/open_manipulator/open_manipulator_bringup/launch/omx_f_follower_ai.launch.py

# Follower: 단독 실행용
nano ~/open_manipulator/open_manipulator_bringup/launch/omx_f.launch.py
```

각 파일에서 `DeclareLaunchArgument('port_name', ...)`에 해당하는 부분을 찾아
`default_value`만 앞에서 확인한 장치 경로로 변경합니다.

```python
# omx_l_leader_ai.launch.py의 port_name 기본값
default_value='/dev/serial/by-id/usb-ROBOTIS_OpenRB-150_11D8FB9C50323952582E3120FF071105-if00',

# omx_f_follower_ai.launch.py와 omx_f.launch.py의 port_name 기본값
default_value='/dev/serial/by-id/usb-ROBOTIS_OpenRB-150_B0A3470150323952582E3120FF071F1D-if00',
```

위 값은 저장소를 만든 PC의 장비 한 세트(2026-12-07 기준) 값입니다. 다른 장비에서는 그대로 쓰지 않습니다.
다른 보드를 연결할 때는 실제 출력의 `usb-ROBOTIS_OpenRB-150_...-if00` 전체 이름으로 바꿉니다.
파일을 고치지 않고 실행할 때 `port_name:=/dev/serial/by-id/<장치 이름>` 인자로 넘겨도 됩니다.
이미 파일에 들어 있는 ID가 현재 보드의 ID와 같다면 변경하지 않아도 됩니다.
Nano에서는 `Ctrl+O` → Enter로 저장하고 `Ctrl+X`로 종료합니다.

공식 가이드의 `~/ros2_ws/src/open_manipulator/...`는 컨테이너 내부 워크스페이스 경로입니다.
Docker 안에서 수정하려면 아래 명령을 사용합니다. 컨테이너는 root 사용자이므로
공식 문서의 `sudo nano`에서 `sudo`를 생략합니다.

```bash
# 호스트에서 진입
./docker/container.sh enter

# 컨테이너 안에서 편집하는 경우
nano ~/ros2_ws/src/open_manipulator/open_manipulator_bringup/launch/omx_l_leader_ai.launch.py
nano ~/ros2_ws/src/open_manipulator/open_manipulator_bringup/launch/omx_f_follower_ai.launch.py
nano ~/ros2_ws/src/open_manipulator/open_manipulator_bringup/launch/omx_f.launch.py
```

호스트 저장소가 `/root/ros2_ws/src/open_manipulator/`에 마운트되므로
호스트 또는 컨테이너 중 한 곳에서만 수정하면 됩니다.

### 포트 변경 시 확인할 파일 전체 범위

아래 경로는 저장소 루트 기준입니다.

| 파일 | 역할 / 변경 여부 |
| --- | --- |
| `open_manipulator_bringup/launch/omx_l_leader_ai.launch.py` | Leader 포트: 위 Leader ID 적용 |
| `open_manipulator_bringup/launch/omx_f_follower_ai.launch.py` | Teleoperation 및 Docker OMX bringup 서비스의 Follower 포트: 위 Follower ID 적용 |
| `open_manipulator_bringup/launch/omx_f.launch.py` | 팔로워 단독 실행 포트: 위 Follower ID 적용 |
| `open_manipulator_bringup/launch/omx_ai.launch.py` | Leader / Follower launch를 호출하므로 별도 포트 수정 불필요 |
| `open_manipulator_description/urdf/omx_l/omx_l.urdf.xacro`, `open_manipulator_description/urdf/omx_f/omx_f.urdf.xacro` | 위 bringup launch가 `port_name`을 전달하므로 기본값 수정 불필요 |
| `open_manipulator_description/ros2_control/omx_l.ros2_control.xacro`, `open_manipulator_description/ros2_control/omx_f.ros2_control.xacro` | URDF에서 받은 포트를 하드웨어에 전달하므로 기본값 수정 불필요 |
| `docker/s6-services/open_manipulator_bringup/run` | OMX 모드에서 `omx_f_follower_ai.launch.py`를 실행하므로 별도 ID 수정 불필요 |

현재 Teleoperation / 팔로워 단독 실행에서는 위 **launch 3개 파일**만 맞추면 됩니다.
다른 로봇 모델의 launch, 컨트롤러 YAML, Dockerfile / Compose,
`trajectory_to_isaac.py`, Isaac Sim USD에는 USB ID를 추가할 필요가 없습니다.

사용자 정의 launch나 Xacro 직접 실행으로 하드웨어를 구성할 경우에는 `port_name`에
해당 보드의 고정 경로를 명시적으로 전달합니다. 위 bringup을 거치지 않으면 Xacro의
`ttyACM` 기본값이 사용될 수 있습니다.

### 3. 수정 내용을 컨테이너 워크스페이스에 반영

호스트에서 수정했다면 `./docker/container.sh enter`로 진입한 뒤,
**컨테이너 안에서** bringup 패키지만 다시 빌드합니다.

```bash
cd /root/ros2_ws
colcon build --symlink-install --packages-select open_manipulator_bringup
source install/setup.bash

# 두 장치가 컨테이너에서도 보이는지 확인
ls -al /dev/serial/by-id/
```

이 포트 설정만 변경했다면 Docker 이미지를 다시 빌드할 필요는 없습니다.
두 보드가 연결되고 설정이 반영되었으면 아래 Teleoperation을 실행합니다.

## Teleoperation 실행

컨테이너가 실행 중인 상태에서 다음 순서로 실행합니다.
Cyclone DDS에서는 별도의 Zenoh 데몬을 실행하지 않습니다.

```bash
# 호스트에서 Docker 컨테이너 진입
./docker/container.sh enter

# 컨테이너 안에서 Teleoperation 실행
ros2 launch open_manipulator_bringup omx_ai.launch.py
```

## Isaac Sim으로 Teleoperation 명령 전달

Teleoperation을 실행한 터미널은 유지하고, 새 호스트 터미널에서
Docker에 진입해 변환 스크립트를 실행합니다.

```bash
# 호스트에서 실행
cd ~/open_manipulator
./docker/container.sh enter

# 컨테이너 안에서 실행
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 /root/ros2_ws/src/open_manipulator/trajectory_to_isaac.py
```

스크립트는 `/leader/joint_trajectory`의 목표 관절 위치를
`/isaac/joint_command` (`sensor_msgs/msg/JointState`)로 변환해 발행합니다.
스크립트를 실행한 터미널은 유지합니다.

Isaac Sim에서는 ROS Domain ID를 `39`, ROS2 Subscribe Joint State의
Topic Name을 `/isaac/joint_command`로 설정하고, Articulation Controller에
연결한 뒤 Play를 누릅니다.

명령 전달 여부는 ROS 환경이 설정된 별도 터미널에서 확인할 수 있습니다.

```bash
ros2 topic echo /isaac/joint_command --once
```

## Isaac Lab 시연 데이터 수집 및 리플레이

호스트의 `~/isaacsim`과 `~/IsaacLab`을 사용합니다. uv나 별도 가상환경은 필요하지 않습니다.
Teleoperation을 실행한 상태에서, 새 호스트 터미널 두 개를 사용합니다.

```bash
# 호스트 터미널 1: Leader 명령 중계
cd ~/open_manipulator
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
./isaaclab/run.sh relay
```

```bash
# 호스트 터미널 2: Isaac Lab 장면 실행 및 손목 카메라 포함 데이터 수집
cd ~/open_manipulator
./isaaclab/run.sh record --viz kit --rgb
```

수집 터미널에 `r` + Enter로 녹화를 시작하고, `s` + Enter로 성공 시연을 저장합니다.
`f`는 실패 저장, `d`는 버리기, `reset`은 장면 초기화, `q`는 종료입니다.
데이터는 `isaaclab/datasets/`에 저장됩니다.

```bash
# 저장한 파일 경로로 변경해 리플레이
./isaaclab/run.sh replay --dataset isaaclab/datasets/파일명.hdf5 --viz kit
```

이 방식에서는 위의 `trajectory_to_isaac.py`를 추가로 실행할 필요가 없습니다.
설정과 데이터 구조, 명령 리플레이는 [Isaac Lab 가이드](isaaclab/README.md)를 참고하세요.

## Monami 153 펜 리프트 학습

저장소의 `monami_153.usda`를 사용해 펜 접근·집기·리프트까지 수집하고 학습할 수 있습니다.
위의 ROS 중계를 실행한 상태에서, 새 호스트 터미널에서 시작합니다.

```bash
./isaaclab/run.sh record --task pen_lift --input_source udp \
  --gripper_profile precision --contact_profile robust \
  --control_hz 30 --physics_hz 480 \
  --position_jitter 0.004 --yaw_jitter 0.04 --seed 43 \
  --auto_save_success --viz kit \
  --dataset isaaclab/datasets/pen_teleop_001.hdf5
```

수집 터미널의 `r` + Enter로 녹화합니다. 펜 전체가 3 cm 이상 떠 있고 양쪽 손가락
접촉이 0.5초 유지되면 성공 시연으로 자동 저장합니다. Leader를 시작 자세로 맞춘 뒤
`reset` 후 다음 시연을 수집합니다. 손목 RGB는 자동 저장됩니다.
우선 일관된 성공 시연 10개를 목표로 수집하고 `q`로 녹화를 종료합니다.

```bash
# 시연 리플레이
./isaaclab/run.sh replay --dataset isaaclab/datasets/pen_teleop_001.hdf5 --viz kit
```

이 정책은 Isaac Sim용이며 실물 로봇에는 명령을 발행하지 않습니다.
학습에는 실제 성공 시연이 필요합니다. 기존 실험에서 성공한 전체 동작 예측 방식을 사용하며,
사람 시연의 길이에 맞춰 학습 구간을 계산합니다. 학습 명령과 검증 시연·새 초기화 평가는
[PEN_LIFT_IL.md](isaaclab/PEN_LIFT_IL.md)에 정리되어 있습니다.

BC 모델에서 PPO 보정 학습을 이어가고 흔들림·마찰 변화 조건을 평가하는 절차는
[PEN_LIFT_RL.md](isaaclab/PEN_LIFT_RL.md)를 참고하세요.

## Camera Node

시연 데이터 녹화를 위해 카메라가 연결된 머신에서 카메라 노드를 실행합니다.
Docker 환경을 사용하는 경우 해당 머신의 컨테이너에 진입한 뒤 실행합니다.
ROS_DOMAIN_ID는 다른 노드와 동일하게 `39`로 맞춥니다.

기본 설정으로 실행하려면 다음 명령을 사용합니다.

```bash
ros2 launch open_manipulator_bringup camera_usb_cam.launch.py
```

카메라 토픽 namespace와 비디오 장치를 명시하려면 `name`과
`video_device` 인자를 전달합니다.

```bash
ros2 launch open_manipulator_bringup camera_usb_cam.launch.py name:=camera1 video_device:=/dev/video0
```

`/dev/video0`는 실제 카메라 장치 경로에 맞게 변경합니다.

## 현재 셸에서만 임시 변경

이미 접속한 컨테이너에서 다음 명령을 실행합니다.

```bash
export ROS_DOMAIN_ID=39
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
echo "$ROS_DOMAIN_ID"
echo "$RMW_IMPLEMENTATION"
```

이 설정은 현재 셸과 이후 그 셸에서 실행하는 프로세스에만 적용됩니다.
이미 실행 중인 ROS 노드나 다른 셸에는 적용되지 않으므로 해당 노드는
변경한 환경에서 다시 실행해야 합니다. ROS 통신에 참여하는 다른 장비도
같은 `ROS_DOMAIN_ID`를 사용하도록 설정합니다.
호스트에서 ROS 명령이나 relay를 사용할 때도 `rmw_cyclonedds_cpp`로 맞춥니다.
RMW를 변경한 터미널에서 `ros2 daemon stop`으로 이전 CLI 데몬을 종료한 뒤
`ros2 topic list` 등으로 다시 확인합니다.
