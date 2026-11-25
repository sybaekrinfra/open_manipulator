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
./isaaclab/run.sh record --task pen_lift --auto_save_success --viz kit \
  --dataset isaaclab/datasets/pen_001.hdf5
```

수집 터미널의 `r` + Enter로 녹화합니다. 펜 전체가 3 cm 이상 떠 있고 양쪽 손가락
접촉이 0.5초 유지되면 성공 시연으로 자동 저장합니다. `reset` 후 다음 시연을 수집합니다.
손목 RGB는 자동 저장되며, 검증용 에피소드 분리를 위해 성공 시연을 최소 2개 수집합니다.

```bash
# 시연 리플레이
./isaaclab/run.sh replay --dataset isaaclab/datasets/pen_001.hdf5 --viz kit

# 성공 시연의 손목 영상과 관절 상태로 모방학습
./isaaclab/run.sh train --dataset isaaclab/datasets/pen_001.hdf5 \
  --epochs 50 --output isaaclab/checkpoints/pen_bc_001

# Isaac Sim 안에서 카메라 기반 정책 실행 및 리프트 성공률 평가
./isaaclab/run.sh policy --checkpoint isaaclab/checkpoints/pen_bc_001/best.pt \
  --episodes 10 --viz kit
```

이 정책은 Isaac Sim용이며 실물 로봇에는 명령을 발행하지 않습니다.
학습에는 실제 성공 시연이 필요합니다. 자세한 절차와 판정 기준은
[펜 리프트 가이드](isaaclab/PEN_LIFT.md)에 정리되어 있습니다.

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
