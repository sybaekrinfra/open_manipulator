# 1. OMX-AI 시스템 구성

실습은 Leader 조작, Follower 제어, 영상 수집, 정책 추론, 시뮬레이션으로 나뉩니다. 이 경계를 알아야 카메라 연결 실패와 모델 실패를 구별할 수 있습니다.

| 구성 | 역할 | 현재 설정 |
|---|---|---|
| OMX Leader | 사람이 시연하는 입력 장치 | USB 직렬 연결 |
| OMX Follower | 실제 물체를 잡는 로봇 | ROS 제어기 사용 |
| ROS 2 | 관측·명령 전달 | Jazzy, Cyclone DDS, 도메인 39 |
| 손목 카메라 | 실제 관측 영상 | `/dev/video0`, ROS `/wrist_camera/image_raw` |
| Isaac Sim / Isaac Lab | 가상 물리와 장면, 학습 환경 | 설치된 `~/isaacsim`, `~/IsaacLab` |
| LeRobot | 데이터셋·정책·학습 도구 | 새 전환 경로에서 버전 고정 |
| LeIsaac | Isaac Lab과 LeRobot을 연결하는 프로젝트 | OMX 기본 지원으로 간주하지 않음 |

![조립이 끝난 OMX-AI 한 세트](assets/omx_ai_20261207/OMX-01.jpg)

*조립이 끝난 OMX-AI 한 세트. 앞쪽이 Leader, 뒤쪽이 손목 카메라를 단 Follower입니다.*

현재 관절 명령은 `joint1`부터 `joint5`, `gripper_joint_1` 순서의 6개 절대 목표각이며 단위는 rad입니다. `gripper_joint_2`는 mimic 관절로, 독립 명령을 예측하지 않습니다. 실제 명령 토픽은 `/leader/joint_trajectory`, 관측은 `/joint_states`입니다.

## 설치와 기동

Docker 기동·진입, ROS 설정, 직렬 장치 지정은 [LAUNCH.md](../LAUNCH.md)를 사용합니다. `/dev/ttyACM0` 같은 번호는 재연결 때 바뀔 수 있으므로 `/dev/serial/by-id/`로 Leader와 Follower를 구분합니다. 이 책에서 다른 장치의 직렬 번호를 독자에게 그대로 복사하도록 안내하지 않습니다.

```bash
cd ~
git clone https://github.com/sybaekrinfra/open_manipulator.git
cd ~/open_manipulator
git rev-parse HEAD
```

![Clone 결과](assets/omx_ai_20261207/OMX-02-clone.jpg)

![저장소 폴더 구조](assets/omx_ai_20261207/OMX-02-Tree-crop.jpg)

*Clone 결과와 저장소 폴더 구조. 사진은 `~/Desktop`에서 실행한 화면이며, 이 문서의 명령은 `~/open_manipulator`를 기준으로 합니다.*

Leader USB만 연결한 상태와 Follower USB만 연결한 상태에서 각각 `ls -al /dev/serial/by-id/`를 실행해 두 장치를 구분합니다.

![Leader만 연결했을 때의 serial ID](assets/omx_ai_20261207/OMX-03.jpg)

![Leader에 이어 Follower만 연결했을 때의 ID](assets/omx_ai_20261207/OMX-04.jpg)

*첫 줄이 Leader, 둘째 줄이 Follower의 ID입니다. 장비마다 ID가 다릅니다.*

![Follower launch 파일의 port_name 기본값](assets/omx_ai_20261207/OMX-05.jpg)

*`omx_f_follower_ai.launch.py`의 `port_name` 기본값에 이 장비의 Follower ID를 넣은 예. 파일을 고치지 않고 `port_name:=` 인자로 넘겨도 됩니다.*

```bash
cd ~/open_manipulator
docker compose -f docker/docker-compose.yml up -d --pull never
./docker/container.sh enter
```

`./docker/container.sh start`는 배포 이미지를 내려받으므로 로컬 설정(도메인 39, Cyclone DDS)이 빠질 수 있습니다. 로컬 이미지를 처음 만들 때는 [LAUNCH.md](../LAUNCH.md)의 `docker compose ... build`를 먼저 실행합니다. 노트북마다 도메인 번호를 다르게 할 때는 호스트 `~/.bashrc`와 `docker/docker-compose.yml`의 `ROS_DOMAIN_ID`를 같은 값으로 바꾸고, 호스트와 컨테이너에서 `printenv ROS_DOMAIN_ID`가 같은지 확인합니다.

현재 환경은 uv나 가상환경을 사용하지 않습니다. ROS 입출력은 시스템 ROS Python, 학습·Isaac 실행은 Isaac Sim 내장 Python을 사용합니다. 새 모델 의존성을 설치할 때 기존 Isaac의 torch·numpy를 함께 교체하지 않습니다.

2026-12-03 로컬 확인값은 Isaac Sim `6.0.1-rc.7`, Isaac Lab `6.1.11`, RTX 6000 Ada 약 48GiB입니다. 이것은 LeIsaac 공식 호환 조합을 검증했다는 뜻이 아닙니다. 교육 재현 환경은 실제 사용한 패키지·모델 revision을 함께 기록해야 합니다.

## 원격조작과 모나미 펜 들기

컨테이너 터미널 두 개에서 Follower와 Leader를 따로 실행합니다. 재생 단계에서 Leader만 종료하기 쉽습니다.

```bash
# 컨테이너 터미널 A: Follower
ros2 launch open_manipulator_bringup omx_f_follower_ai.launch.py
# 컨테이너 터미널 B: Leader
ros2 launch open_manipulator_bringup omx_l_leader_ai.launch.py
```

펜을 단단히 쥐도록 Leader 그리퍼 오프셋을 `-0.08`로 설정해 두었습니다(`open_manipulator_bringup/config/omx_l_leader_ai/hardware_controller_manager.yaml`).

![원격조작](assets/omx_ai_20261207/OMX-06.jpg)

*앞쪽 Leader를 손으로 움직이면 뒤쪽 Follower가 같은 자세를 따라갑니다.*

![원격조작으로 펜을 든 Follower](assets/omx_ai_20261207/OMX-07.jpg)

*원격조작으로 모나미 볼펜을 들어 올린 Follower. VLA 자율 파지가 아니라 사람이 Leader로 조작한 결과입니다. 이 로봇 1대에서 10회 중 10회 성공했습니다.*

## 카메라

![카메라 장치 확인](assets/omx_ai_20261207/OMX-08.jpg)

*`ls /dev/video*` 결과. 이 장비에서는 카메라 하나에 `/dev/video0`과 `/dev/video1`이 함께 보입니다.*

카메라만 확인할 때는 `./isaaclab/run.sh deploy-view --camera /dev/video0`(RViz 표시, `--no_rviz`면 발행만)을, 실물 관측을 Isaac에서 볼 때는 `./isaaclab/run.sh deploy-view --kit --camera /dev/video0`을 사용합니다. `/dev/video0`이 항상 손목 카메라는 아니므로 `ls -al /dev/video*`로 먼저 확인합니다. 이 화면은 실측 관절을 표시하는 뷰어입니다. 같은 화면에서 보인다는 이유로 가상 물리나 정책 성공률까지 검증된 것은 아닙니다.
