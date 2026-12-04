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

현재 관절 명령은 `joint1`부터 `joint5`, `gripper_joint_1` 순서의 6개 절대 목표각이며 단위는 rad입니다. `gripper_joint_2`는 mimic 관절로, 독립 명령을 예측하지 않습니다. 실제 명령 토픽은 `/leader/joint_trajectory`, 관측은 `/joint_states`입니다.

## 설치와 기동

Docker 기동·진입, ROS 설정, 직렬 장치 지정은 [LAUNCH.md](../LAUNCH.md)를 사용합니다. `/dev/ttyACM0` 같은 번호는 재연결 때 바뀔 수 있으므로 `/dev/serial/by-id/`로 Leader와 Follower를 구분합니다. 이 책에서 다른 장치의 직렬 번호를 독자에게 그대로 복사하도록 안내하지 않습니다.

```bash
cd ~/open_manipulator
./docker/container.sh start
./docker/container.sh enter
```

현재 환경은 uv나 가상환경을 사용하지 않습니다. ROS 입출력은 시스템 ROS Python, 학습·Isaac 실행은 Isaac Sim 내장 Python을 사용합니다. 새 모델 의존성을 설치할 때 기존 Isaac의 torch·numpy를 함께 교체하지 않습니다.

2026-12-03 로컬 확인값은 Isaac Sim `6.0.1-rc.7`, Isaac Lab `6.1.11`, RTX 6000 Ada 약 48GiB입니다. 이것은 LeIsaac 공식 호환 조합을 검증했다는 뜻이 아닙니다. 교육 재현 환경은 실제 사용한 패키지·모델 revision을 함께 기록해야 합니다.

실물 관측을 Isaac에서 볼 때는 `./isaaclab/run.sh deploy-view --kit --camera /dev/video0`을 사용합니다. 이 화면은 실측 관절을 표시하는 뷰어입니다. 같은 화면에서 보인다는 이유로 가상 물리나 정책 성공률까지 검증된 것은 아닙니다.
